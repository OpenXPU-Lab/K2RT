"""Use a real ORT session with the local mock executable only."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import ctypes as ct
import gc
import os
import sys
import numpy as np
import onnx
from check import session
from telemetry import snapshot
from verify import REF,GRAPH,require
sys.path.append(str(Path(__file__).resolve().parents[1]/"pooled"))
from convert import convert
from test_convert import model


def reject(fn,needle):
    try:
        fn()
    except Exception as error:
        if needle in str(error):
            return
        raise
    raise AssertionError("expected "+needle)


def main(out):
    path=out/"mock/plugin.so"
    require(b"K2RT_MOCK_FAIL" in (out/"mock/k2rt-card-worker").read_bytes(),"need mock worker")
    lib=ct.CDLL(str(path))
    source=onnx.load(out/"release/model.onnx")
    for pd,digest in [(None,GRAPH),(1,REF["converted"])]:
        require(sha256(convert(source,pd).SerializeToString()).hexdigest()==digest,"converted graph")
    require(sha256(source.SerializeToString()).hexdigest()==REF["release"]["model.onnx"],"model mutation")
    for sample in (model(m=None),model(val=-128),model(zero=1),model(k=2048,val=127)):
        reject(lambda:convert(sample),"")
    target=convert(model())
    attrs={a.name:a.i for a in target.graph.node[0].attribute}
    require(attrs=={"ordinal":0,"m":32},"placement hint leaked")
    for setting,bad,needle in [
        ("K2RT_ORT_FC_BYTES","1","budget too small"),("K2RT_ORT_FC_BYTES","100","load FC"),
        ("K2RT_ORT_FC_BYTES","-1","K2RT_ORT_FC_BYTES"),("K2RT_ORT_GUARD","2","K2RT_ORT_GUARD"),
        ("K2RT_ORT_CONCURRENCY","3","K2RT_ORT_CONCURRENCY")]:
        os.environ[setting]=bad
        reject(lambda:session(target,path),needle)
        del os.environ[setting]
    os.environ.update(K2RT_ORT_CONCURRENCY="2",K2RT_ORT_GUARD="1")
    ref=session(model())
    card=session(target,path)
    reject(lambda:card.run(None,{"X":np.full((32,128),-128,np.int8)}),"activation -128")
    require(all(snapshot(lib,i)["latest"]["owners"][0]["launches"]==0 for i in range(2)),"invalid launch")
    rng=np.random.default_rng(123)
    jobs=[rng.integers(-127,128,(32,128),dtype=np.int8) for i in range(16)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs=list(pool.map(lambda x:card.run(None,{"X":x})[0],jobs))
    for x,y in zip(jobs,outputs):
        np.testing.assert_array_equal(y,ref.run(None,{"X":x})[0])
    del card
    gc.collect()
    owners=[snapshot(lib,i) for i in range(2)]
    require(all(a["closed"] and not a["failed"] for a in owners),"close")
    counts=[a["latest"]["owners"][0]["launches"] for a in owners]
    require(min(counts)>0 and sum(counts)==16,"request balance")
    for fault in ["stream","copy","wait","submit","free"]:
        os.environ["K2RT_MOCK_FAIL"]=fault
        if fault in ("stream","copy"):
            reject(lambda:session(target,path),"load FC")
        else:
            s=session(target,path)
            if fault!="free":
                reject(lambda:s.run(None,{"X":jobs[0]}),"card FC")
                reject(lambda:s.run(None,{"X":jobs[1]}),"retired")
            del s
            gc.collect()
            require(snapshot(lib,0)["failed"]==1,"failure not recorded")
            if fault=="free":
                require(snapshot(lib,0)["release"]!=0,"release error")
        del os.environ["K2RT_MOCK_FAIL"]
    for a in target.graph.node[0].attribute:
        if a.name=="ordinal":
            a.i=1
    reject(lambda:session(target,path),"unsupported card")
    print("PASS legacy and logical conversion, invalid settings, four submitters, five worker faults, close")


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
