"""Offline only. Run normal calls then exercise failures against isolated SDK doubles."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import torch
from check_card import register, run_case, require
from verify import verify

def rejected(call, error):
    try:
        call()
    except RuntimeError as e:
        require(error in str(e),"unexpected failure "+str(e))
        print("rejected",str(e).splitlines()[0])
        return
    raise RuntimeError("unexpected success or fallback")

def test():
    register("/tmp/mock/k2rt_torch.so")
    maps=Path("/proc/self/maps").read_text().splitlines()
    for name in ("libxpurt.so.1","libk2rt.so","libk2rt-kl1.so","libk2rt_card.so"):
        expected=Path("/tmp/mock")/name
        require({line.split()[-1] for line in maps if line.endswith("/"+name)}=={str(expected)},name)
    require(b"K2RT_TEST_FAULT" in Path("/tmp/mock/libxpurt.so.1").read_bytes() and
            b"K2RT_MOCK_FAIL" in Path("/tmp/mock/k2rt-card-worker").read_bytes(),"SDK doubles")
    for profile in ("auto","quota"):
        for stage in ("audit","single"):
            folder=Path(sys.argv[1])/f"{profile}-{stage}"
            folder.mkdir()
            os.chdir(folder)
            run_case(profile,stage)
            print(verify(folder,profile,stage))
    def matrix(m,k,value=1):
        return torch.full((m,k),value,dtype=torch.int8).to("kunlun:0")
    x,b=matrix(32,128),matrix(128,256)
    op=torch.ops.k2rt_storage
    mm=lambda:torch._int_mm(x,b)
    def check_thread():
        y=mm()
        require(torch.equal(y.cpu(),torch.full((32,256),128,dtype=torch.int32)),"thread result")
        return op.card_receipt()[1]["budget"]
    with ThreadPoolExecutor(max_workers=1) as pool:
        require(pool.submit(check_thread).result()==0 and check_thread()==90000,"caller-local budget")
    for fail in ("copy","submit","wait","free"):
        os.environ["K2RT_MOCK_FAIL"]=fail
        try:
            rejected(mm,"close -7" if fail=="free" else "_int_mm card")
            rejected(op.card_receipt,"no successful")
        finally:
            del os.environ["K2RT_MOCK_FAIL"]
    op.card_budget(50000)
    rejected(mm,"load -8")
    op.card_budget(0)
    rejected(lambda:torch._int_mm(matrix(32,128,-128),b),"exact range")
    rejected(lambda:torch._int_mm(x,matrix(128,256,-128)),"exact range")
    rejected(lambda:torch._int_mm(matrix(32,1152,127),matrix(1152,128,127)),"exact range")
    rejected(lambda:torch._int_mm(matrix(31,128),b),"unsupported dimensions")
    require(check_thread()==0,"recovery")
    # Cover M- and N-split shapes larger than the hardware smoke case.
    for m,k,n,cap,axis in [(256,1024,128,700000,3),(128,1024,1024,1900000,2),
                           (32,4096,128,0,1)]:
        op.card_budget(cap)
        left=(torch.arange(m*k).view(m,k)%99-49).to(torch.int8)
        right=(torch.arange(k*n).view(k,n)%85-42).to(torch.int8)
        if k==4096:
            left.fill_(-64)
            right.fill_(64)
        gold=left.int() @ right.int()
        output=torch._int_mm(left.to("kunlun:0"),right.to("kunlun:0"))
        fields=op.card_receipt()[1]
        require(fields["axis"]==axis and torch.equal(output.cpu(),gold),"large matrix")
        print("PASS mock logical M,K,N",m,k,n,"axis",axis,"elements",gold.numel())
        del output
    del x,b
    op.close()
    print("PASS logical FC status propagation, no stale receipt, range, quota, thread isolation, reuse")
if __name__=="__main__":
    test()
