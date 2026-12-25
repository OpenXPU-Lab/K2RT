# SPDX-License-Identifier: Apache-2.0
"""Explicit, synthetic-only native regression. Pass the trusted local .so and SHA."""
from pathlib import Path
from itertools import combinations
from unittest.mock import patch
import math
import random
import struct
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
from k2rt_quality.kernel import Kernel,check_rows
from test_accelerated import fixture
import test_matrix
from k2rt_quality.accelerated import fast
from k2rt_quality.metrics import compare,row


def pack(seq):
    return struct.pack("<%df"%len(seq),*seq)


def run(k,wide):
    rng=random.Random(75)
    for j in range(100):
        n=(2,3,64,513)[j%4]
        m=(1e-30,.001,1.,20.,128.,1e33)[j%6]
        x=[rng.uniform(-m,m) for _ in range(n)]
        data=[pack([v+(rng.random()-.5)*s*m for v in x]) for s in (0.,1e-5,.01,2.)]
        check_rows(k,data,n,j%n)
    for a in (26,54,55,60):
        t=2.**(-a)
        data=[pack([0.,0.]),pack([0.,t]),pack([-0.,0.]),pack([100.,100.])]
        r=check_rows(k,data,2,1)[0]
        assert math.isclose(r["kl"],t*t/8,rel_tol=1e-12) and math.isclose(r["tv"],t/4,rel_tol=1e-12)
    for val in (float("nan"),float("inf"),-float("inf")):
        try:k([bytes(8),bytes(8),pack([0.,val])],2,-1)
        except ValueError:continue
        raise AssertionError("nonfinite")
    pairs,detail=fixture(k,all_rows=True)
    assert detail["ALL_CAP64"]["first_scored"]==[400,0]
    assert pairs["MASK_SPLIT"]["standard"]["top1_agree"]==253
    test=test_matrix.Matrix()
    ordinary=test.trial()
    with patch.object(test_matrix,"matrix",lambda path,key:fast(path,key,k)[0]):
        accelerated=test.trial()
        test.test_negative()
    for name,out in ordinary["pairs"].items():
        alt=accelerated["pairs"][name]
        for field in ("first","rows","changed"):
            assert out[field]==alt[field]
        for a,b in zip(out["points"],alt["points"],strict=True):
            for field in a:
                assert (math.isclose(a[field],b[field],rel_tol=5e-12,abs_tol=5e-14)
                        if type(a[field]) is float else a[field]==b[field])
    print("native synthetic 600 random edges, tiny KL/TV, nonfinite and full four-arm ledger rows passed")
    if not wide:return
    n=130560
    data=[pack([float((j*17)%257)*.04+(1e-4*a if j%11==0 else 0.) for j in range(n)])
          for a in range(4)]
    t=time.perf_counter()
    vecs=[row(d) for d in data]
    for x,y in combinations(vecs,2):
        compare(x,y,32768)
        _=[v.index(max(v))==32768 for v in (x,y)]
    first=time.perf_counter()-t
    t=time.perf_counter()
    for _ in range(8):
        k(data,n,32768)
    per=(time.perf_counter()-t)/8
    print("one synthetic 130560-wide row, Python six incl unpack",first,
          "s, CPU helper mean of eight",per,"s, no disk/model/price")
    check_rows(k,data,n,32768)
    final=bytes((n-1)*4)+pack([1.])
    r=k([bytes(n*4)]*3+[final],n,0)[-1]
    assert r["first"]==n-1 and r["tops"]==(0,n-1)
    print("all six wide oracles and final word passed")


if __name__=="__main__":
    if not __debug__:raise SystemExit("assertions required")
    run(Kernel(sys.argv[1],sys.argv[2]),sys.argv[3:]==["--wide"])
