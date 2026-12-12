"""Run against a linked extension. The CLI caller must own the KL1 hardware window."""
import gc
import os
import sys
import threading
import types
import torch
from pathlib import Path

class Device(types.ModuleType):
    parent_pid=os.getpid()
    @staticmethod
    def is_available():
        return torch.ops.k2rt_storage.available()
    @staticmethod
    def current_device():
        return 0
    @staticmethod
    def device_count():
        return int(Device.is_available())
    @staticmethod
    def _is_in_bad_fork():
        return Device.parent_pid!=os.getpid()

def register(plugin):
    torch.ops.load_library(str(Path(plugin).resolve()))
    torch.utils.rename_privateuse1_backend("kunlun")
    torch._register_device_module("kunlun",Device("kunlun"))

def check(plugin):
    register(plugin)
    assert torch.kunlun.is_available()
    for dtype in (torch.int8,torch.int32,torch.float32):
        x=torch.arange(-32,32,dtype=dtype).reshape(8,8)
        device=x.to("kunlun:0")
        assert device.device.type=="kunlun" and device.device.index==0
        out=device.cpu()
        assert torch.equal(out,x)
        try: torch.sin(device)
        except (NotImplementedError,RuntimeError): pass
        else: raise AssertionError("unsupported arithmetic unexpectedly ran")
        del device
    try: torch.empty((4,),device="kunlun:1")
    except RuntimeError: pass
    else: raise AssertionError("unknown logical device")
    box=[torch.empty(17,dtype=torch.uint8,device="kunlun")]
    t=threading.Thread(target=box.clear);t.start();t.join();gc.collect()
    torch.ops.k2rt_storage.close()
    print("PrivateUse1 native storage: 3 typed round trips, cross-thread delete and explicit rejection passed")

if __name__=="__main__":check(sys.argv[1])

