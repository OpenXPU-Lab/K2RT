"""Admit the pinned torchtune FeedForward through torch.export and a resident graph."""
import hashlib
import json
from pathlib import Path
import sys
import time
import types
import torch

from lower import allocate, lower, require, stablehlo
from verify import check_program, verify
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"frameworks/torch"))
from qwen_fixture import MODULE, LICENSE, check, fixture, write_data


def save(path, d):
    with path.open("x") as f:
        json.dump(d, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


@torch.no_grad()
def main(lib, model, upstream, out, offline):
    worker = (lib/"k2rt-tensor-worker").read_bytes()
    require((b"MOCK free" in worker) == offline and (b"libxpurt.so" in worker) != offline, "worker profile")
    require(str(torch.__version__) == "2.11.0+cpu", "PyTorch 2.11.0+cpu required")
    torch.set_num_threads(1)
    source = upstream/"feed_forward.py"
    check(source, MODULE)
    check(upstream/"LICENSE", LICENSE)
    module = types.ModuleType("torchtune_feed_forward")
    exec(compile(source.read_bytes(), str(source), "exec"), module.__dict__)
    report = dict(backend="mock" if offline else "sdk", torch=str(torch.__version__),
                  files={p:hashlib.sha256((lib/p).read_bytes()).hexdigest()
                         for p in ("k2rt-tensor-worker", "libk2rt.so", "libk2rt_tensor.so")})
    x, net = fixture(model/"model.safetensors", report, module)
    ref = net(x)
    report["input"] = write_data(out/"input.f32", x)
    report["reference"] = write_data(out/"reference.f32", ref)
    start = time.monotonic_ns()
    ep = torch.export.export(net, (x,), strict=False)
    ir, tensors = lower(ep, x)
    plan = allocate(ir)
    mlir = stablehlo(ir)
    report["export_and_plan_ns"] = time.monotonic_ns()-start
    (out/"model.mlir").write_text(mlir)
    (out/"export.txt").write_text(str(ep))
    save(out/"plan.json", dict(ir=ir, allocation=plan))
    save(out/"inputs.json", report)
    check_program(out)
    print("export", ir, plan)
    if offline:
        from oracle import compile_cpu
        compile_cpu(out, tensors, ref)
    from resident import run
    run(lib, out, ir, tensors, ref, plan)
    save(out/"verified.json", verify(out,report["backend"]))
    if offline:
        from tests_offline import suite
        save(out/"controls.json", suite(lib,out))


if __name__ == "__main__":
    require(len(sys.argv)==5 or sys.argv[5:]==["--offline"], "LIB MODEL UPSTREAM OUT [--offline]")
    main(*map(Path,sys.argv[1:5]), len(sys.argv)==6)
