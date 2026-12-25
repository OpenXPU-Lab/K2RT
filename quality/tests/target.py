# SPDX-License-Identifier: Apache-2.0
"""Approved CPU host only. Check exact agreement with the existing matrix ABI."""
from pathlib import Path
import math
import random
import struct
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from k2rt_quality.kernel import Kernel
from k2rt_quality.integrity import require
from k2rt_quality.metrics import row


def test(k):
    require(k.single is not None,"single-arm symbol required")
    rng=random.Random(512)
    for n in (2,3,128,513,130560):
        for scale in (0.,.01,22.,1e30):
            data=struct.pack("<%df"%n,*(rng.uniform(-scale,scale) for _ in range(n)))
            values=row(data)
            for label in (-1,n-1):
                top,loss=k.target(data,n,label)
                original=k((data,)*3,n,label)[0]
                peak=max(values)
                require(values.index(peak)==top==original["tops"][0],"argmax")
                if label>=0:
                    exact=math.log(math.fsum(math.exp(x-peak) for x in values))+(peak-values[label])
                    require(original["reference_nll"]==loss and
                            math.isclose(loss,exact,rel_tol=5e-12,abs_tol=5e-14),"NLL")
                else:
                    require(loss is None,"unscored")
    for x in (math.nan,math.inf,-math.inf):
        for label in (-1,1):
            try:
                k.target(struct.pack("<ff",0,x),2,label)
            except ValueError:
                continue
            raise ValueError("nonfinite accepted")
    data=struct.pack("<%df"%n,*(rng.uniform(-10.,10.) for _ in range(n)))
    for name,call in (("target",lambda:k.target(data,n,1)),("matrix",lambda:k((data,)*3,n,1))):
        start=time.perf_counter()
        for _ in range(16):
            call()
        print(name,"seconds per synthetic scored row, no IO",(time.perf_counter()-start)/16)


if __name__=="__main__":
    test(Kernel(sys.argv[1],sys.argv[2]))
