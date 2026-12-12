"""Compare complete, synchronous ORT requests with all graph resource costs included."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import onnxruntime as ort

p=argparse.ArgumentParser(description=__doc__)
for n in ("model","plugin","fixture","library_dir","output"): p.add_argument(n,type=Path)
args=p.parse_args()
opts=ort.SessionOptions()
opts.intra_op_num_threads=opts.inter_op_num_threads=1
start=time.perf_counter_ns()
opts.register_custom_ops_library(str(args.plugin.resolve()))
session=ort.InferenceSession(str(args.model),opts,providers=["CPUExecutionProvider"])
init_ns=time.perf_counter_ns()-start
# Confirm the live process selected exactly the private build requested for each arm.
names={"libk2rt.so","libk2rt-kl1.so","libk2rt-ort.so"}
observed={name:set() for name in names}
for row in Path("/proc/self/maps").read_text().splitlines():
    fields=row.split(maxsplit=5)
    if len(fields)==6:
        path=Path(fields[5])
        if path.name in observed: observed[path.name].add(path.resolve())
loaded={}
for name in sorted(names):
    expected=(args.plugin if name=="libk2rt-ort.so" else args.library_dir/name).resolve(strict=True)
    if observed[name]!={expected}: raise RuntimeError(f"loaded {name}: {observed[name]}")
    loaded[name]=hashlib.sha256(expected.read_bytes()).hexdigest()
x=np.fromfile(args.fixture/"x.bin",np.int8).reshape(1,64)
reference=(args.fixture/"y.expected").read_bytes()
times=[]
outputs=[]
for i in range(9):
    before=time.perf_counter_ns()
    y,=session.run(None,{"pixels":x})
    elapsed=time.perf_counter_ns()-before
    if y.dtype!=np.int32 or y.shape!=(1,32) or y.astype("<i4").tobytes()!=reference:
        raise RuntimeError("application output drift")
    times.append(elapsed)
    outputs.append(y.astype("<i4").tobytes())
with args.output.open("xb") as f: f.write(b"".join(outputs))
print(json.dumps(dict(ort=ort.__version__,loaded=loaded,init_ns=init_ns,request_ns=times,
                      samples=9,sha256=hashlib.sha256(b"".join(outputs)).hexdigest())))
