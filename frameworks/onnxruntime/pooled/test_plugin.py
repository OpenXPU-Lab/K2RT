"""Use the real ORT and Rust owner with the local SDK double only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import ctypes as ct
import gc
import os
import sys
import numpy as np
from onnx import helper as h, TensorProto as T
from check import session,snapshot
from convert import convert
from test_convert import model


def rejected(fn, message):
    try:
        fn()
    except Exception as exc:
        if message not in str(exc):
            raise
        return
    raise AssertionError("expected failure: "+message)


def main():
    path=Path(sys.argv[1]).resolve()
    if path.name!="plugin.so" or path.parent.name!="mock":
        raise ValueError("host-only test plugin required")
    lib=ct.CDLL(str(path))
    source=model()
    converted=convert(source,1)
    if "K2RT_MOCK_FAIL" in os.environ:
        fault=os.environ["K2RT_MOCK_FAIL"]
        if fault in ("weight","guard","wait","submit"):
            s=session(converted,path)
            args={"X":np.ones((32,128),np.int8)}
            rejected(lambda:s.run(None,args),{"guard":"guard corruption","weight":"immutable operand",
                                              "wait":"pooled FC","submit":"pooled FC"}[fault])
            rejected(lambda:s.run(None,args),"retired")
            del s
            gc.collect()
            if snapshot(lib)["error"]!=1:
                raise AssertionError("failure not recorded")
        elif fault=="free":
            s=session(converted,path)
            del s
            gc.collect()
            if snapshot(lib)["error"]!=1 or not snapshot(lib)["release_error"]:
                raise AssertionError("release failure not recorded")
        else:
            rejected(lambda:session(converted,path),{"stream":"open","copy":"acquire"}[fault])
        print("PASS rejected",fault)
        return
    cpu=session(source)
    s=session(converted,path)
    bad=np.full((32,128),-128,np.int8)
    rejected(lambda:s.run(None,{"X":bad}),"activation -128")
    if snapshot(lib)["fc_calls"]:
        raise AssertionError("invalid activation reached the SDK")
    rng=np.random.default_rng(4321)
    cases=[rng.integers(-127,128,(32,128),dtype=np.int8) for _ in range(8)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(lambda a:s.run(None,{"X":a})[0],cases))
    for a,b in zip(cases,results):
        np.testing.assert_array_equal(b,cpu.run(None,{"X":a})[0])
    stats=snapshot(lib)
    if stats["fc_calls"]!=8 or stats["resident_hits"]!=24 or stats["backing_allocs"]!=1:
        raise AssertionError(stats)
    del s
    gc.collect()
    if not snapshot(lib)["consumed"] or snapshot(lib)["error"]:
        raise AssertionError("owner close")
    del converted.graph.initializer[:]
    converted.graph.input.append(h.make_tensor_value_info("W",T.INT8,[128,128]))
    rejected(lambda:session(converted,path),"constant B")
    print("PASS concurrent callers and rejected runtime overrides")


if __name__=="__main__":
    main()
