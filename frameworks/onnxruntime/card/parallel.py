"""Two concurrent requests on one logical ORT session, with or without replication."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
import ctypes as ct
import gc
import json
import os
import sys
import threading
import numpy as np
import onnx
import onnxruntime as ort
from check import session,oracle,run
from convert import convert,require
from telemetry import snapshot,current,event,growth


def main(root,plugin,profile,stage):
    require(ort.__version__=="1.23.2" and onnx.__version__=="1.19.1","version mismatch")
    pairs={"audit":0,"single":1,"run":15,"burst":1}[stage]
    lanes={"shared":1,"replicas":2,"fixed":1,"background":1,"eager":2}[profile]
    adaptive_test=profile in ("fixed","background","eager")
    require(stage!="burst" or adaptive_test,"burst needs a serial prefix")
    for key in ("K2RT_ORT_CONCURRENCY","K2RT_ORT_FC_BYTES","K2RT_ORT_GUARD"):
        os.environ.pop(key,None)
    if profile!="background":
        os.environ["K2RT_ORT_CONCURRENCY"]=str(lanes)
    if stage in ("audit","single"):
        os.environ["K2RT_ORT_GUARD"]="1"
    raw=(root/"input.bin").read_bytes()
    rows=np.frombuffer(raw,np.uint8).reshape(1797,65)
    source=onnx.load(root/"model.onnx")
    w={v.name:onnx.numpy_helper.to_array(v) for v in source.graph.initializer}
    cpu=session(source)
    target=convert(source)
    lib=ct.CDLL(str(plugin))
    start=perf_counter_ns()
    card=session(target,plugin)
    create_ns=perf_counter_ns()-start
    before=[snapshot(lib,j) for j in range(lanes)]
    jobs=[]
    for i in range(15 if stage in ("burst","run") else 8 if pairs else 0):
        batch=rows[i*128:i*128+128]
        x=np.zeros((128,64),np.int32)
        x[:len(batch)]=batch[:,:64]
        expected=oracle(x,w)
        reference=run(cpu,x)[0]
        for a,b in zip(expected,reference,strict=True):
            require(a.dtype==b.dtype and np.array_equal(a,b),"CPU vs NumPy")
        jobs.append((x,batch[:,64],reference))
    barrier=threading.Barrier(2,timeout=30)
    def invoke(index,sync=True):
        x=jobs[index][0]
        tid=threading.get_native_id()
        if sync:
            barrier.wait()
        begin=perf_counter_ns()
        result=card.run(None,{"pixels":x})
        end=perf_counter_ns()
        return result,tid,begin,end,current(lib)
    rounds=[]
    scores=bytearray()
    correct=0
    def validate(j,output):
        nonlocal correct
        actual,tid,begin,end,receipt=output
        _,labels,expected=jobs[j]
        digests={}
        for name,a,b in zip(("features","projection","activation","scores"),actual,expected,strict=True):
            require(a.dtype==b.dtype and np.array_equal(a,b),f"batch {j} inconsistent {name}")
            digests[name]=sha256(a.tobytes()).hexdigest()
        valid=actual[-1][:len(labels)]
        scores.extend(valid.tobytes())
        correct+=int((valid.argmax(axis=1)==labels).sum())
        return dict(index=j,rows=len(labels),tid=tid,begin_ns=begin,end_ns=end,
                    digests=digests,receipt=event(receipt))
    def resident():
        try:
            snapshot(lib,1)
        except ValueError:
            return 1
        return 2
    extra={}
    if adaptive_test:
        extra["concurrency"]=os.environ.get("K2RT_ORT_CONCURRENCY")
        extra["initial_owners"]=resident()
        extra["prefix"]=validate(0,invoke(0,False)) if pairs else None
        extra["prefix_owners"]=resident()
        extra["prefix_state"]=[snapshot(lib,j) for j in range(lanes)]
        extra["wave_owners"]=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i in range(pairs):
            indexes=[i,(i+7)%15]
            futures=[pool.submit(invoke,j) for j in indexes]
            requests=[validate(j,future.result()) for j,future in zip(indexes,futures)]
            rounds.append(requests)
            if adaptive_test:
                extra["wave_owners"].append(resident())
    if adaptive_test:
        extra["tail"]=[]
        if stage=="burst":
            for index in range(1,15):
                if index!=7:
                    extra["tail"].append(validate(index,invoke(index,False)))
    start=perf_counter_ns()
    del card
    gc.collect()
    close_gc_ns=perf_counter_ns()-start
    if adaptive_test:
        extra["growth"]=growth(lib)
        require(extra["growth"]["status"]!=3,"deferred failure")
        if resident()>lanes:
            before.append(snapshot(lib,3))
            lanes+=1
    after=[snapshot(lib,j) for j in range(lanes)]
    for item in after:
        require(not item["failed"] and not item["release"] and item["closed"]==1,"owner close")
    result=dict(pid=os.getpid(),stage=stage,profile=profile,ordinal=0,close_gc_ns=close_gc_ns,ort=ort.__version__,
                onnx=onnx.__version__,numpy=np.__version__,model=sha256(source.SerializeToString()).hexdigest(),
                converted=sha256(target.SerializeToString()).hexdigest(),input_sha256=sha256(raw).hexdigest(),
                create_ns=create_ns,calls=pairs*2+int(bool(pairs and adaptive_test))+len(extra.get("tail",[])),
                rows=len(scores)//40,correct=correct,
                score_sha256=sha256(scores).hexdigest(),before=before,rounds=rounds,after=after,**extra)
    Path("y.bin").write_bytes(scores)
    Path("receipt.json").write_text(json.dumps(result,indent=2)+"\n")
    print("PASS",profile,stage,correct,result["rows"])


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]).resolve(),sys.argv[3],sys.argv[4])
