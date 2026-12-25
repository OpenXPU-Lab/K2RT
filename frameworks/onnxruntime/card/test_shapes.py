"""Exercise the logical converter and real ORT kernel against the mock SDK."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import gc
import os
from pathlib import Path
import sys
import numpy as np
from check import session
from test_card import reject,model,convert
from telemetry import snapshot
from verify import require


def main(out):
    path=out/"mock/plugin.so"
    require(b"K2RT_MOCK_FAIL" in (out/"mock/k2rt-card-worker").read_bytes(),"mock required")
    lib=ct.CDLL(str(path))
    rng=np.random.default_rng(233)
    for m,n,k,b in [(32,256,128,127),(96,384,256,127),(64,128,2048,64),(32,128,4096,32)]:
        src=model(m,k,n,val=-b)
        reject(lambda:convert(src,1),"unverified physical FC")
        target=convert(src)
        x=rng.integers(-127,128,(m,k),dtype=np.int8)
        x[0,:]=127
        ref=session(src).run(None,{"X":x})[0]
        card=session(target,path)
        y=card.run(None,{"X":x})[0]
        np.testing.assert_array_equal(y,ref)
        require(snapshot(lib,0)["load"]["max_abs_w"]==b,"weight bound")
        reject(lambda:snapshot(lib,1),"missing")
        del card
        gc.collect()
        require(snapshot(lib,0)["closed"]==1,"owner close")
        print("PASS mock logical shape M,N,K,max_abs_w",m,n,k,b)
    for bad in [model(m=31),model(n=192),model(k=192),model(k=4224),model(m=1<<29),
                model(m=0),model(k=2048,val=65),model(k=4096,val=-33)]:
        reject(lambda:convert(bad),"")
    # Matched capacity for a 32x256x128 matrix permits two N shards only.
    os.environ["K2RT_ORT_FC_BYTES"]="90000"
    src=model(32,128,256)
    cpu=session(src)
    card=session(convert(src),path)
    jobs=[rng.integers(-127,128,(32,128),dtype=np.int8) for _ in range(8)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs=list(pool.map(lambda x:card.run(None,{"X":x})[0],jobs))
    for x,y in zip(jobs,outputs):
        np.testing.assert_array_equal(cpu.run(None,{"X":x})[0],y)
    require(snapshot(lib,0)["latest"]["plan"]["axis"]==2,"expected N split")
    reject(lambda:snapshot(lib,1),"missing")
    del card
    gc.collect()
    require(snapshot(lib,0)["closed"]==1,"split owner close")
    del os.environ["K2RT_ORT_FC_BYTES"]
    print("PASS eight invalid logical cases, concurrent requests on both occupied domains")


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
