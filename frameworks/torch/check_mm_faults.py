"""Host-only PrivateUse1 checks. Requires the KL1 C mock, never a device."""
import gc
import os
from pathlib import Path
import sys
from concurrent.futures import ThreadPoolExecutor

import torch
from check import register

def rejected(call,contains=None):
    try:
        call()
    except (NotImplementedError,RuntimeError) as exc:
        if contains and contains not in str(exc):
            raise AssertionError(str(exc)) from exc
        return
    raise AssertionError("unexpected success or fallback")

def main(mock):
    loaded=[Path(row.split(maxsplit=5)[5]).resolve() for row in Path('/proc/self/maps').read_text().splitlines()
            if '/libxpurt.so' in row and len(row.split(maxsplit=5))==6]
    if set(loaded)!={mock.resolve(strict=True)} or b'K2RT_TEST_FAULT\0' not in mock.read_bytes():
        raise RuntimeError("wrong SDK double")
    device='kunlun:0'
    a=torch.tensor([[-128,1,4,127],[127,4,1,-128]],dtype=torch.int8)
    b=torch.tensor([[2,3],[4,-8],[-5,1],[9,12]],dtype=torch.int8)
    gold=a.int() @ b.int()
    x,y=a.to(device),b.to(device)
    rejected(torch.ops.k2rt_storage.close,'live tensors')
    rejected(lambda:torch._int_mm(x,b))
    wrong=torch.ones((4,2),dtype=torch.uint8).to(device)
    rejected(lambda:torch._int_mm(x,wrong),'contiguous int8')
    del wrong
    wrong=torch.ones((3,2),dtype=torch.int8).to(device)
    rejected(lambda:torch._int_mm(x,wrong),'contiguous int8')
    del wrong
    wide=torch.ones((1,65),dtype=torch.int8).to(device)
    tall=torch.ones((65,1),dtype=torch.int8).to(device)
    rejected(lambda:torch._int_mm(wide,tall),'unsupported dimensions')
    del wide,tall

    def foreign(_):
        result=torch._int_mm(x,y)
        assert result.device.type=='kunlun' and result.device.index==0
        assert torch.equal(result.cpu(),gold)
    with ThreadPoolExecutor(max_workers=3) as threads:
        list(threads.map(foreign,range(6)))
    # These statuses can only originate inside the real graph submission.
    # A hidden CPU implementation would instead return a numeric result.
    for fault in ('first-arg','second-arg','wait'):
        os.environ['K2RT_TEST_FAULT']=fault
        rejected(lambda:torch._int_mm(x,y),'_int_mm failed')
        del os.environ['K2RT_TEST_FAULT']
        with ThreadPoolExecutor(max_workers=1) as threads:
            status=threads.submit(torch.ops.k2rt_storage.drain_graph).result()
        assert status==(0 if fault=='wait' else -1),(fault,status)
        foreign(None)
    del x,y
    gc.collect()
    torch.ops.k2rt_storage.close()
    print('PASS _int_mm 6 threaded requests, mixed devices/shape/type/width rejection, first/second setup and wait faults, explicit drain, reuse and close')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    path,mock=map(Path,sys.argv[1:])
    register(path)
    main(mock)
