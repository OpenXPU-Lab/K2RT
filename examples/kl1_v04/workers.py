"""Independently pinned raw-Q8 full-worker projections and a real-weight component fixture."""

from dataclasses import replace
import json

from compiler.v04.commands import Operation, View

from . import archives as a


PINS = {
    "gemm_q8": (3312, "b5db8009e74b587f3d535f9df9e370669c2cfc5d6565635bf045409f8b6e3f7a",
                "f1ab6efee653b073037f72dbed851378d01da27225d519003b70c7a9bcefa369"),
    "gemv_q8": (2044, "5f513d231e753350e17250ce8f6cf3f3266b0b5818a66c7499e70bd1587383a2",
                "c3f8f3cb8fa8aa50b05ad391561731853c7224c871691749d7e28c94e7935e7d"),
}
KERNELS = tuple(replace(a.CATALOG[a.PREFIX + name], symbol=a.PREFIX + name + "_full", cost=-1) for name in PINS)


def load_images(assets):
    images = {}
    for name, (size, digest, elf_digest) in PINS.items():
        base = name + "_full"
        payloads = []
        for build in ("build-a", "build-b"):
            root = assets / "quant" / build
            payload = a.checked(root / f"{base}.bin", digest)
            elf = a.checked(root / f"{base}.elf", elf_digest)
            a.require(len(payload) == size and len(payload) % 4 == 0 and payload in elf, "invalid full-worker payload/ELF binding")
            payloads.append(payload)
        a.require(payloads[0] == payloads[1], "full-worker independent builds differ")
        images[a.PREFIX + base] = (dict(sha256=digest, payload_bytes=size, pc=0, elf_sha256=elf_digest), payloads[0])
    return images


def fixture_plan(owner, mode, guard, compile_ops):
    width = 28 if mode == "prefill" else 1
    outputs = inputs = a.HIDDEN
    sizes = (outputs * (inputs // 32) * 34, width * inputs * 4, width * outputs * 4)
    slots, guards, offset = [], [], 0
    for size in sizes:
        slots.append(View(owner, a.IO, offset, size))
        offset += size
        guards.append(View(owner, a.IO, offset, len(guard)))
        offset += len(guard)
    capacities = {(owner, a.IO): offset - len(guard)}
    operation = Operation(owner, a.CATALOG[a.PREFIX + "gemv_q8"].signature, (*slots, outputs, inputs, width))
    return capacities, compile_ops((operation,), capacities), slots, guards, slots[-1]


def fixture_data(assets, source, mode, reference, fixture):
    import numpy as np

    manifest = json.loads(a.checked(assets / "single" / "plan.json", a.PLANS["single"]))["weights"]
    _, _, slots, _, output = fixture

    def read(name, offset=0, size=None):
        spec = manifest[name]
        if size is None:
            size = spec["nbytes"]
        a.require(0 <= offset <= spec["nbytes"] - size, "real fixture weight read exceeds the pinned tensor")
        source.seek(spec["file_offset"] + offset)
        data = source.read(size)
        a.require(len(data) == size, f"short real fixture read of {name}")
        return data

    def unpack(data):
        blocks = np.frombuffer(data, dtype="u1").reshape(-1, 34)
        scales = np.frombuffer(blocks[:, :2].copy().tobytes(), dtype="<f2").astype(np.float64)
        return (blocks[:, 2:].view("i1").astype(np.float64) * scales[:, None]).reshape(-1, a.HIDDEN)

    row_bytes = a.HIDDEN // 32 * 34
    tokens = reference["prompt"] if mode == "prefill" else [reference["greedy"][0]]
    embedding_bytes = b"".join(read("token_embd.weight", t * row_bytes, row_bytes) for t in tokens)
    embedding = unpack(embedding_bytes)
    scale = np.frombuffer(read("blk.0.attn_norm.weight"), dtype="<f4").astype(np.float64)
    activation = (embedding / np.sqrt(np.mean(embedding ** 2, axis=1, keepdims=True) +
                                      reference["config"]["epsilon"]) * scale).astype("<f4")
    real_weights = read("blk.0.attn_q.weight")
    independent = activation.astype(np.float64) @ unpack(real_weights).T
    a.require(independent.size * 4 == output.size, "projection reference output extent")
    return tuple(zip(slots, (real_weights, activation.tobytes(), b"\xa5" * output.size), strict=True)), independent
