# SPDX-License-Identifier: Apache-2.0
"""Pinned Qwen block-0 inputs shared by graph export and the PyTorch runner."""
import hashlib
import json
import struct


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


MODEL = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
MODULE = "a549ca727c6e9230c7947b96156cf6591db6341c0cf1e535e253fb89ca161250"
LICENSE = "8ef78c2d6e787b103a0548e73ba2cfe68bc469b5b0e6f5e7db649f1312f4f2a6"
# Independent one-token sequences, taken from this checkpoint's vocab.json.
PROMPTS = ("Hello What How Why Where When Who This That I We You They Today Please Tell "
           "Show Give Write Code Make Read Draw First Green Blue Water Light World China Compute Book")
TOKENS = [9707,3838,4340,10234,9064,4498,15191,1986,4792,40,1654,2610,6865,15364,5501,
          40451,7812,35127,7985,2078,8078,4418,8137,5338,19576,10331,28253,13911,10134,
          22282,46254,7134]


def check(path, expected):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4<<20), b""):
            sha.update(chunk)
    require(sha.hexdigest()==expected, "unexpected input " + str(path))


def write_data(path, t):
    import torch
    raw = bytes(t.contiguous().view(torch.uint8).flatten().tolist())
    with path.open("xb") as f:
        f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def fixture(model, report, module):
    check(model, MODEL)
    import torch
    from torch.nn import functional as F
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
