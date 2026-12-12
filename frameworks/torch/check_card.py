"""One controlled PrivateUse1 request. The real plugin requires an exclusive window."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from check import register

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def blob(t):
    return bytes(t.contiguous().view(torch.uint8).flatten().tolist())

def execute(profile, stage):
    device=torch.device("kunlun:0")
    # Standard X[M,K] @ B[K,N]. No device partitions or K2RT-specific layout here.
    i=torch.arange(32).view(-1,1)
    j=torch.arange(256).view(1,-1)
    t=torch.arange(128)
    a=(((i+5)*(t+3)+i*7)%61-30).to(torch.int8)
    b=(((j+9)*(t[:,None]+7)+j//13)%67-33).to(torch.int8)
    gold=a.int() @ b.int()
    torch.ops.k2rt_storage.card_budget(90000 if profile=="quota" else 0)
    x=a.to(device)
    w=b.to(device)
    require(x.device==w.device==device,"input placement")
    result=dict(profile=profile,stage=stage,torch=str(torch.__version__),device=str(device),
                inputs_sha256=hashlib.sha256(blob(a)+blob(b)).hexdigest(),
                input_upload_bytes=x.nbytes+w.nbytes)
    if stage=="audit":
        require(torch.equal(x.cpu(),a) and torch.equal(w.cpu(),b),"round trip")
        try:
            torch._int_mm(x,w.cpu())
        except RuntimeError as e:
            require("requires both inputs" in str(e),"unexpected mixed-device error")
        else:
            raise RuntimeError("mixed device operation succeeded")
        result.update(mixed_rejected=True,audit_download_bytes=x.nbytes+2*w.nbytes)
    else:
        begin=time.monotonic_ns()
        out=torch._int_mm(x,w)
        end=time.monotonic_ns()
        require(out.device==device and out.dtype==torch.int32 and out.is_contiguous(),"output placement")
        bdf,receipt=torch.ops.k2rt_storage.card_receipt()
        values=out.cpu()
        require(torch.equal(values,gold),"CPU int32 comparison")
        with Path("y.bin").open("xb") as f:
            f.write(blob(values))
        result.update(bdf=bdf,receipt=receipt,shape=list(out.shape),dtype=str(out.dtype),
                      output_device=str(out.device),output_download_bytes=out.nbytes,
                      begin_ns=begin,end_ns=end)
    return result

def run_case(profile,stage):
    r=execute(profile,stage)
    torch.ops.k2rt_storage.close()
    r.update(closed=True)
    with Path("torch.json").open("x") as f:
        json.dump(r,f,sort_keys=True,indent=2)
    print("PASS torch logical",profile,stage)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("plugin",type=Path)
    p.add_argument("profile",choices=("auto","quota"))
    p.add_argument("stage",choices=("audit","single"))
    args=p.parse_args()
    require(str(torch.__version__)=="2.11.0+cpu","unexpected PyTorch version")
    register(args.plugin)
    run_case(args.profile,args.stage)

if __name__=="__main__":
    main()
