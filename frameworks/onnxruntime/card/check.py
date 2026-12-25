"""Full-session exactness, thread handoff and resident-weight accounting."""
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
from convert import convert, require

from telemetry import snapshot


def session(model, plugin=None):
    options=ort.SessionOptions()
    options.intra_op_num_threads=options.inter_op_num_threads=1
    options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    if plugin:
        options.register_custom_ops_library(str(plugin))
    return ort.InferenceSession(model.SerializeToString(),options,providers=["CPUExecutionProvider"])


def run(s,x):
    caller=threading.get_native_id()
    start=perf_counter_ns()
    result=s.run(None,{"pixels":x})
    return result,perf_counter_ns()-start,caller


def oracle(p,w):
    f=np.clip(p@w["embed"],0,127).astype(np.int8)
    # Exact integer multiplication and accumulation with a separate implementation.
    y=f.astype(np.int32)@w["dense"].astype(np.int32)
    a=np.minimum(np.maximum(y,0)//w["divisor"].item(),127).astype(np.int32)
    return f,y,a,a@w["head"]


def main(root,plugin,profile,stage):
    require(ort.__version__=="1.23.2" and onnx.__version__=="1.19.1","version mismatch")
    count={"audit":0,"single":1,"run":15}[stage]
    raw=(root/"input.bin").read_bytes()
    rows=np.frombuffer(raw,np.uint8).reshape(1797,65)
    source=onnx.load(root/"model.onnx")
    w={v.name:onnx.numpy_helper.to_array(v) for v in source.graph.initializer}
    cpu=session(source)
    target=convert(source)
    os.environ['K2RT_ORT_FC_BYTES']=str({'quota':2<<20,'auto':0}[profile])
    os.environ['K2RT_ORT_GUARD']=str(int(stage!='run'))
    lib=ct.CDLL(str(plugin))
    start=perf_counter_ns()
    gpu=session(target,plugin)
    create_ns=perf_counter_ns()-start
    before=snapshot(lib)
    rounds=[]
    scores=bytearray()
    correct=0
    with ThreadPoolExecutor(max_workers=1) as pool:
        for i in range(count):
            batch=rows[i*128:i*128+128]
            x=np.zeros((128,64),np.int32)
            x[:len(batch)]=batch[:,:64]
            expected=oracle(x,w)
            def invoke():
                return pool.submit(run,gpu,x).result() if i%2 else run(gpu,x)
            # Two synchronous calls alternate their order. Neither timing includes the oracle.
            if i%4 in (0,3):
                ref,base_ns,_=run(cpu,x)
                actual,wall_ns,caller=invoke()
            else:
                actual,wall_ns,caller=invoke()
                ref,base_ns,_=run(cpu,x)
            observed=snapshot(lib)
            require(not observed["failed"] and observed["tid"]==before["tid"] and
                    observed["load"]==before["load"] and observed["info"]==before["info"],"owner drift")
            digests={}
            for name,a,b,c in zip(("features","projection","activation","scores"),expected,ref,actual,strict=True):
                require(a.dtype==b.dtype==c.dtype and np.array_equal(a,b) and np.array_equal(a,c),
                        f"round {i} inconsistent {name}")
                digests[name]=sha256(c.tobytes()).hexdigest()
            valid=actual[-1][:len(batch)]
            scores.extend(valid.tobytes())
            correct+=int((valid.argmax(axis=1)==batch[:,64]).sum())
            rounds.append(dict(rows=len(batch),cpu_ns=base_ns,ort_ns=wall_ns,caller_tid=caller,
                               digests=digests,receipt=observed['latest']))
    start=perf_counter_ns()
    del gpu
    gc.collect()
    close_gc_ns=perf_counter_ns()-start
    after=snapshot(lib)
    require(not after["failed"] and not after["release"] and after["closed"]==1
            and after["tid"]==before["tid"] and after["latest"]==(
                rounds[-1]["receipt"] if count else before["latest"]), "owner close")
    receipt=dict(pid=os.getpid(),stage=stage,profile=profile,ordinal=0,close_gc_ns=close_gc_ns,ort=ort.__version__,onnx=onnx.__version__,numpy=np.__version__,
                 model=sha256(source.SerializeToString()).hexdigest(),converted=sha256(target.SerializeToString()).hexdigest(),
                 input_sha256=sha256(raw).hexdigest(),create_ns=create_ns,calls=count,
                 rows=sum(r["rows"] for r in rounds),correct=correct,score_sha256=sha256(scores).hexdigest(),
                 before=before,rounds=rounds,after=after)
    Path("y.bin").write_bytes(scores)
    Path("receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(f"PASS ort-card {profile} calls={count} correct={correct}/{receipt['rows']}",flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]).resolve(),sys.argv[3],sys.argv[4])
