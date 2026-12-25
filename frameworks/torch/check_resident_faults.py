"""Fault injection for an offline SDK double. Never use the SDK worker."""
import gc
import json
import os
from pathlib import Path
import sys

import torch
from check_resident import dev, op, register, rejected, require

root = Path("/tmp/mock")
worker = (root/"k2rt-tensor-worker").read_bytes()
require(b"MOCK free" in worker and b"K2RT_MOCK_FAIL" in worker and
        b"libxpurt.so" not in worker, "not the mock worker")
register(root/"k2rt_torch.so")
for name in ("libk2rt.so", "libk2rt_tensor.so", "libxpurt.so.1"):
    files = {r.split()[-1] for r in Path("/proc/self/maps").read_text().splitlines()
             if r.endswith("/"+name)}
    require(files == {str(root/name)}, "wrong library "+name)
report = {}
for fault, code in (("copy",86),("submit",84),("wait",85)):
    os.environ["K2RT_MOCK_FAIL"] = fault
    host = torch.ones(32,128)
    if fault=="copy":
        rejected(report,fault,lambda: host.to(dev))
    else:
        x = host.to(dev)
        rejected(report,fault,x.relu)
        require("opcode=1" in report["rejected"][fault],fault)
        rejected(report,fault+"_read",x.cpu)
        del x
    gc.collect()
    d = report[fault] = op.resident_stats()
    require(d["failed"]==1 and d["0.sdk"]==code and d["nodes"]==0 and
            d["0.d2h_bytes"]==0 and "sdk="+str(code) in report["rejected"][fault],fault)
    rejected(report,fault+"_close",op.close)
    require("closing FP32 owner" in report["rejected"][fault+"_close"],fault)
    del os.environ["K2RT_MOCK_FAIL"]
with (Path(sys.argv[1])/"faults.json").open("x") as f:
    json.dump(report,f,indent=2,sort_keys=True)
print("PASS resident copy, submit and wait error propagation")

