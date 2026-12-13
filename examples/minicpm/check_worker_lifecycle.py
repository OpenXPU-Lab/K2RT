# SPDX-License-Identifier: Apache-2.0
"""CPU-only retirement and compact-scale checks using the existing XDNN test double."""

import argparse
import ctypes as c
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import sys
import threading
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import worker_lifecycle


P = c.c_void_p
I = c.c_int
U = c.c_uint64
COUNTERS = ("owner generation stream capacity free_bytes largest_free pinned_bytes deferred_bytes "
            "peak_bytes requests granted reused resident_hits backing_allocs h2d_bytes d2h_bytes").split()


class Stats(c.Structure):
    _fields_ = ([(name,U) for name in COUNTERS] + [("pd",c.c_uint32),("failed",c.c_uint32)] +
                [(name,U) for name in ("uploads weight_bytes linear gated submit_ns wait_ns waits "
                                      "upload_calls download_calls upload_ns download_ns").split()])


def bind(lib, name, *args):
    call = getattr(lib,name)
    call.argtypes = args
    call.restype = I
    return call


def check(rc):
    if rc:
        raise RuntimeError(f"mock ABI status {rc}")


def operation(lib, compact, shapes):
    ctx = P()
    selectors = {"K2RT_W8_HOST_CORR":"1", "K2RT_W8_REUSE_SCRATCH":"1",
                 "K2RT_W8_LAZY_FACTORS":str(int(compact)), "K200_W8A16_LIB":lib._name}
    with patch.dict(os.environ,selectors):
        check(bind(lib,"k2rt_w8_open_v1",c.POINTER(P),I,I,U)(c.byref(ctx),0,1,128<<20))
    owner = ctx.value
    close = bind(lib,"k2rt_vllm_w8_retire_v1",c.POINTER(P))
    put = bind(lib,"k2rt_w8_weight_v1",P,I,P,P,I,I)
    fc = bind(lib,"k2rt_w8_linear_v1",P,I,P,P,I,I,I)
    gated = bind(lib,"k2rt_w8_gated_v1",P,I,I,P,P,I,I,I)
    get_stats = bind(lib,"k2rt_w8_stats_get_v1",P,c.POINTER(Stats))
    hashes = sha256()
    try:
        for weight_id,n,k in ((1,384,128),(2,128,192),(3,1024,128)):
            w = (c.c_int8*(n*k))()
            factor = (c.c_float*n)(*(0.25+(j%9)*0.125 for j in range(n)))
            for j in range(n):
                w[j*k+(j%k)] = 127
                w[j*k+((j+1)%k)] = -19
            check(put(ctx,weight_id,w,factor,n,k))
        for m in shapes:
            data = struct.pack("<"+"e"*(m*128),*(0.25+(i%13)*0.0625 for i in range(m*128)))
            x = c.create_string_buffer(data)
            y = (c.c_uint16*(m*1024))()
            z = (c.c_uint16*(m*128))()
            check(fc(ctx,3,x,y,m,1024,128))
            check(gated(ctx,1,2,x,z,m,128,192))
            hashes.update(bytes(y))
            hashes.update(bytes(z))
        stats = Stats()
        check(get_stats(ctx,c.byref(stats)))
        assert stats.linear==stats.gated==len(shapes) and stats.uploads==3 and stats.backing_allocs==1

        rejected = []
        other = threading.Thread(target=lambda: rejected.append(close(c.byref(ctx))))
        other.start()
        other.join()
        assert rejected==[-4] and ctx.value==owner

        module = ModuleType("vllm.v1.worker.worker_base")
        bridge = ModuleType("vllm_k200_offload.bridge")
        bridge._W8A16_SINGLETON = SimpleNamespace(lib=lib,ctx=ctx)
        original_threads = []

        class WorkerWrapperBase:
            def shutdown(self):
                original_threads.append(threading.get_ident())
                assert ctx.value==owner
                return "worker result"

        module.WorkerWrapperBase = WorkerWrapperBase
        with patch.dict(sys.modules,{module.__name__:module,bridge.__name__:bridge}), \
                patch.dict(os.environ,selectors), patch.object(worker_lifecycle.metadata,"version",return_value="0.25.1"):
            worker_lifecycle.register()
            worker_lifecycle.register()
            assert WorkerWrapperBase().shutdown()=="worker result"
        assert original_threads==[threading.get_ident()] and not ctx.value and close(c.byref(ctx))==0
        return dict(output_sha256=hashes.hexdigest(),h2d_bytes=stats.h2d_bytes,pinned_bytes=stats.pinned_bytes)
    finally:
        if ctx.value:
            check(close(c.byref(ctx)))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("library",type=Path)
    opts = cli.parse_args()
    library = c.CDLL(str(opts.library.resolve(strict=True)))
    if not hasattr(library,"k2rt_mock_only"):
        raise ValueError("CPU test double required")
    receipt = {}
    for name,shapes in (("steady",(1,8,1,8,1)),("growth",(1,8,9,17,33,64,1))):
        eager, compact = (operation(library,mode,shapes) for mode in (False,True))
        assert eager["output_sha256"]==compact["output_sha256"] and eager["pinned_bytes"]>compact["pinned_bytes"]
        if name=="steady":
            assert eager["h2d_bytes"]>compact["h2d_bytes"]
        receipt[name] = dict(eager=eager,compact=compact)
    print(json.dumps(receipt))
    print("W8A16_WORKER_LIFECYCLE_OK",flush=True)


if __name__ == "__main__":
    main()
