"""Device-window entry. The caller supplies a lowered ONNX model and the registered plugin."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import onnxruntime as ort

p=argparse.ArgumentParser(description=__doc__)
for name in ("model","plugin","fixture","output"): p.add_argument(name,type=Path)
a=p.parse_args()
opt=ort.SessionOptions()
opt.intra_op_num_threads=opt.inter_op_num_threads=1
opt.register_custom_ops_library(str(a.plugin.resolve()))
session=ort.InferenceSession(str(a.model),opt,providers=["CPUExecutionProvider"])
x=np.fromfile(a.fixture/"x.bin",dtype=np.int8).reshape(1,64)
begin=time.perf_counter_ns()
y,=session.run(None,{"pixels":x})
elapsed=time.perf_counter_ns()-begin
assert y.shape==(1,32) and y.dtype==np.int32
with a.output.open("xb") as f: f.write(y.astype("<i4").tobytes())
print(json.dumps({"words":int(y.size),"elapsed_ns":elapsed,"ort":ort.__version__}))

