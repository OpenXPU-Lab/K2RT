# SPDX-License-Identifier: Apache-2.0
"""Optional general plugin for explicit W8A16 retirement in vLLM 0.25.1."""

import ctypes
from functools import wraps
from importlib import metadata
import os
from pathlib import Path
import sys


def retire():
    # The framework callback runs on the executing worker. Looking at the
    # existing singleton avoids creating a W8A16 context during shutdown.
    bridge = sys.modules.get("vllm_k200_offload.bridge")
    handle = getattr(bridge, "_W8A16_SINGLETON", None)
    if handle is None or not handle.ctx.value:
        return
    path = Path(os.environ["K200_W8A16_LIB"])
    if not path.samefile(handle.lib._name):
        raise RuntimeError("K2RT worker provider changed")
    close = handle.lib.k2rt_vllm_w8_retire_v1
    close.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    close.restype = ctypes.c_int
    status = close(ctypes.byref(handle.ctx))
    if status or handle.ctx.value:
        print(f"K2RT_W8 worker_retire_error={status} retained={int(bool(handle.ctx.value))}", file=sys.stderr, flush=True)
        raise RuntimeError("K2RT worker owner retirement failed")
    print(f"K2RT_W8 worker_retired pid={os.getpid()}", file=sys.stderr, flush=True)


def register():
    if metadata.version("vllm-cpu").split("+",1)[0] != "0.25.1":
        raise RuntimeError("unsupported vLLM CPU lifecycle")
    from vllm.v1.worker.worker_base import WorkerWrapperBase

    original = WorkerWrapperBase.shutdown
    if getattr(original, "_k2rt_worker_retirement", False):
        return

    @wraps(original)
    def shutdown(worker):
        try:
            return original(worker)
        finally:
            retire()

    shutdown._k2rt_worker_retirement = True
    WorkerWrapperBase.shutdown = shutdown
    print(f"K2RT_W8 worker_lifecycle_hook pid={os.getpid()}", file=sys.stderr, flush=True)
