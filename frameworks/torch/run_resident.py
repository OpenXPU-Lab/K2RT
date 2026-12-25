"""Unmodified torchtune FeedForward on real Qwen2.5 block-0 activations.

Usage: python3 -B run_resident.py PLUGIN QWEN_DIR UPSTREAM_DIR OUTPUT_DIR
The linked runtime selects either the offline mock or the admitted SDK.
"""
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_resident import check_receipts, dev, finish, register, require, snapshot, total

from qwen_fixture import MODEL, MODULE, LICENSE, PROMPTS, TOKENS, check, fixture, write_data

ROUNDS = 2


@torch.no_grad()
def execute(model, upstream, out, report):
    source = upstream / "feed_forward.py"
    check(source, MODULE)
    check(upstream / "LICENSE", LICENSE)
    import types
    module = types.ModuleType("torchtune_feed_forward")
    exec(compile(source.read_bytes(), str(source), "exec"), module.__dict__)
    h, net = fixture(model, report, module)
    gold = net(h)
    report.update(shape=list(gold.shape), input_sha256=write_data(out/"input.f32",h),
                  expected_sha256=write_data(out/"reference.f32",gold))
    uploaded = h.nbytes + sum(p.nbytes for p in net.parameters())
    report["begin_ns"] = time.monotonic_ns()
    net.to(dev)
    x = h.to(dev)
    require(all(str(p.device)==dev for p in net.parameters()) and str(x.device)==dev,"input placement")
    report["uploaded"] = snapshot()
    report["forward_ns"] = []
    for i in range(ROUNDS):
        start = time.monotonic_ns()
        y = net(x)
        report["forward_ns"].append(time.monotonic_ns()-start)
        require(str(y.device)==dev and y.dtype==torch.float32, "output placement")
        if i==0:
            report["first"] = snapshot()
            require(report["first"]["nodes"]==5 and total(report["first"],"d2h_bytes")==0 and
                    total(report["first"],"h2d_bytes")==uploaded, "first forward transfers")
    report["calculated"] = snapshot()
    actual = y.cpu()
    report["end_ns"] = time.monotonic_ns()
    report["downloaded"] = snapshot()
    def ordered(t):
        bits = t.contiguous().view(torch.int32).long()
        return torch.where(bits < 0, -(bits & 0x7fffffff), bits)
    max_ulp = int((ordered(actual)-ordered(gold)).abs().max())
    relative_l2 = float((actual.double()-gold.double()).norm()/gold.double().norm())
    report.update(output_sha256=write_data(out/"output.f32",actual),
                  max_ulp=max_ulp,relative_l2=relative_l2,internal_precision="unmeasured",
                  max_abs=float((actual-gold).abs().max()), atol=1e-4, rtol=1e-4,
                  elements=actual.numel(), rounds=ROUNDS, device=str(y.device))
    with (out/"measurements.json").open("x") as f:
        json.dump(report,f,sort_keys=True,indent=2)
    check_receipts(report,uploaded,actual.nbytes,dict(linear=3*ROUNDS,silu=ROUNDS,mul=ROUNDS))
    require(total(report["uploaded"], "h2d_calls") == 16, "chunk count")
    torch.testing.assert_close(actual,gold,atol=report["atol"],rtol=report["rtol"])


def main():
    plugin, directory, upstream, out = map(Path, sys.argv[1:])
    require(str(torch.__version__)=="2.11.0+cpu", "PyTorch 2.11.0+cpu required")
    torch.set_num_threads(1)
    register(plugin)
    report = {"torch": str(torch.__version__)}
    execute(directory/"model.safetensors", upstream, out, report)
    finish(report, out/"torch_mlp.json")
    print("PASS torchtune FeedForward", report["elements"], report["max_abs"], report["output_sha256"])


if __name__ == "__main__":
    main()
