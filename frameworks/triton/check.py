"""Compare an independently interpreted Triton program and the linked K2RT specialization."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser()
p.add_argument("mode",choices=["interpret","library"])
p.add_argument("out",type=Path)
p.add_argument("--library",type=Path)
p.add_argument("--fixture",type=Path)
p.add_argument("--route",choices=["native","hal"])
p.add_argument("--shape",type=int,nargs=3,default=(1,64,32))
args=p.parse_args()
if args.fixture:
    a=np.fromfile(args.fixture/"tmp.expected",np.int8).reshape(1,64)
    b=np.ascontiguousarray(np.fromfile(args.fixture/"w2.bin",np.int8).reshape(32,64).T)
else:
    rng=np.random.default_rng(5143)
    m,k,n=args.shape
    a=rng.integers(-128,128,(m,k),dtype=np.int8)
    b=rng.integers(-128,128,(k,n),dtype=np.int8)
m,k=a.shape
n=b.shape[1]
gold=a.astype(np.int32) @ b.astype(np.int32)
if args.mode=="interpret":
    assert os.environ.get("TRITON_INTERPRET")=="1"
    import torch
    from projection import projection
    aa,bb=torch.from_numpy(a.copy()),torch.from_numpy(b.copy())
    yy=torch.zeros((m,n),dtype=torch.int32)
    projection[(m,n,1)](aa,bb,yy,K=k,N=n)
    result=yy.numpy()
else:
    ptr=C.c_void_p
    fn=C.CDLL(str(args.library.resolve(strict=True))).k2rt_triton_run
    fn.argtypes=[C.c_int32,ptr,C.c_uint64,ptr,C.c_uint64,ptr,C.c_uint64,C.POINTER(C.c_uint32)]
    fn.restype=C.c_int32
    completed=C.c_uint32()
    result=np.empty((m,n),np.int32)
    status=fn(int(args.route=="hal"),a.ctypes.data,a.nbytes,b.ctypes.data,b.nbytes,
              result.ctypes.data,result.nbytes,C.byref(completed))
    if status!=0 or completed.value!=m*((n+31)//32): raise RuntimeError((status,completed.value))
np.testing.assert_array_equal(result,gold)
if args.fixture:
    assert result.astype("<i4").tobytes()==(args.fixture/"y.expected").read_bytes()
with args.out.open("xb") as f: f.write(result.astype("<i4").tobytes())
print(json.dumps({"mode":args.mode,"route":args.route,"rows":m,"k":k,"cols":n,"checked":result.size}))
