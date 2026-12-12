"""Unmodified torchtune FeedForward on real Qwen2.5 block-0 activations.

Usage: python3 -B run.py PLUGIN QWEN_DIR UPSTREAM_DIR OUTPUT_DIR
The linked runtime selects either the offline mock or the admitted SDK.
"""
import hashlib
import json
from pathlib import Path
import struct
import sys
import time

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "frameworks/torch"))
from check_resident import check_receipts, dev, finish, register, require, snapshot, total

MODEL = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
MODULE = "a549ca727c6e9230c7947b96156cf6591db6341c0cf1e535e253fb89ca161250"
LICENSE = "8ef78c2d6e787b103a0548e73ba2cfe68bc469b5b0e6f5e7db649f1312f4f2a6"
# Independent one-token sequences, taken from this checkpoint's vocab.json.
PROMPTS = ("Hello What How Why Where When Who This That I We You They Today Please Tell "
           "Show Give Write Code Make Read Draw First Green Blue Water Light World China Compute Book")
TOKENS = [9707,3838,4340,10234,9064,4498,15191,1986,4792,40,1654,2610,6865,15364,5501,
          40451,7812,35127,7985,2078,8078,4418,8137,5338,19576,10331,28253,13911,10134,
          22282,46254,7134]
ROUNDS = 2


def check(path, expected):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4<<20), b""):
            sha.update(chunk)
    require(sha.hexdigest()==expected, "unexpected input " + str(path))


def write_data(path, t):
    raw = bytes(t.contiguous().view(torch.uint8).flatten().tolist())
    with path.open("xb") as f:
        f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def fixture(model, report, module):
    check(model, MODEL)
    report.update(model_sha256=MODEL, module_sha256=MODULE, prompts=PROMPTS.split(), ids=TOKENS,
                  source="BF16", compute="FP32", layer=0, weights={})
    with model.open("rb") as f:
        n, = struct.unpack("<Q", f.read(8))
        metadata = json.loads(f.read(n))

        def tensor(key, index=None):
            entry = metadata[key]
            start, end = entry["data_offsets"]
            shape = entry["shape"]
            require(entry["dtype"] == "BF16", key)
            if index is not None:
                require(shape == [151936,896] and 0 <= index < shape[0], key)
                start += 2 * index * 896
                end = start + 2 * 896
                shape = [896]
            f.seek(8+n+start)
            raw = bytearray(f.read(end-start))
            if index is None:
                report["weights"][key] = {"shape":shape,"sha256":hashlib.sha256(raw).hexdigest()}
            return torch.frombuffer(raw, dtype=torch.bfloat16).reshape(shape).float()

        x = torch.stack([tensor("model.embed_tokens.weight", i) for i in TOKENS])
        def get(name):
            return tensor("model.layers.0."+name)
        def norm(y, name):
            return (y * (y.square().mean(dim=-1,keepdim=True)+1e-6).rsqrt()) * get(name+".weight")

        # At one token per sequence attention has a single visible value
        # with probability 1. Repeat each of the two KV heads seven times.
        h = norm(x,"input_layernorm")
        v = F.linear(h, get("self_attn.v_proj.weight"), get("self_attn.v_proj.bias"))
        heads = v.reshape(32,2,64).repeat_interleave(7,dim=1).reshape(32,896)
        residual = x + F.linear(heads, get("self_attn.o_proj.weight"))
        h = norm(residual,"post_attention_layernorm")

        def projection(name):
            weight = get("mlp."+name+"_proj.weight")
            layer = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False, device="meta")
            layer.weight = torch.nn.Parameter(weight, requires_grad=False)
            return layer
        net = module.FeedForward(gate_proj=projection("gate"),down_proj=projection("down"),
                                 up_proj=projection("up")).eval()
    return h, net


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


if __name__ == "__main__":
    plugin, directory, upstream, out = map(Path, sys.argv[1:])
    require(str(torch.__version__)=="2.11.0+cpu", "PyTorch 2.11.0+cpu required")
    torch.set_num_threads(1)
    register(plugin)
    report = {"torch": str(torch.__version__)}
    execute(directory/"model.safetensors", upstream, out, report)
    finish(report, out/"torch_mlp.json")
    print("PASS torchtune FeedForward", report["elements"], report["max_abs"], report["output_sha256"])

