"""Verified v0.3 archived inputs and the application-side image contracts."""

from collections import Counter
from dataclasses import dataclass
import json

from compiler.v04.commands import BUFFER, U32, Copy, Kernel, Operation, Signature, View, check_view, lower, overlaps

from .harness import FEATURES, checked, file_hash, require


WEIGHTS = "c5415f8989bf88a8288f1b55a3cc371af53c07b0faa220a63bd7a990cfaba078"
IMAGE_CATALOG = "f1f54b5429ce7a0e1bf955522094276e2aa1ac8c3025e7884dff1fc9fabd6525"
PLANS = {
    "single": "8b8e7d603f5f46f35781be242715412e183f35f8b8cb7211f971b392ffe32200",
    "graph": "b0af8f729f48b2357faf6e411fcc4bca9e7b63f9daffa40e90e0d9d0551bbe6c",
    "last": "1bd8d47a4e3d80faccb7e46865f93781b931c70d48a3af6b2804c006c2de1837",
}
REFERENCE = "e7bd417db261b3ee18f5c32a2c5d3c625d2b3a447bd182ba5189838090d5ae3b"
CALL_HASHES = (
    "7b7b3963b8f0dac1acbc493f19e137a474f3e7b316979b2d794be80674dfdf5a",
    "292d7092bda45e22bb6314afaa0e4d0e0c0c9ec2ed4e70405136514175209279",
    "57ed6cc66b7cd342af1dcd755d4d6c93a6c46bb39e74b6a1ae338517604e73a9",
    "5a84048b189a1f6821a5a02491e6473b0dba109a9461da2a2e1568f42e5c1030",
    "9f16e2e53551a5c15eeb4861a1577630b1e257fa87d9643c58e65d71f8bcb94a",
    "539d5073553c98d31f1bc37d293f1f7c84f75a18a7bde5a1a7f02b4e2b835eca",
)
HIDDEN, FFN, VOCAB, HEADS, KV_HEADS, DIM = 2048, 6144, 130560, 16, 2, 128
CONST, HISTORY, SCRATCH, IO = range(4)
PREFIX = "k2rt_v03_"


def spans(name, scalars):
    if name in ("embed_q8", "gemv_q8", "gemm_q8"):
        n, k, t = scalars
        valid_shape = ((n, k) == (VOCAB, HIDDEN) if name == "embed_q8" else
                       (k == HIDDEN and n in (256, HIDDEN, FFN, VOCAB)) or (k == FFN and n == HIDDEN))
        require(valid_shape and 1 <= t <= 28 and (name != "gemv_q8" or t == 1)
                and (name != "gemm_q8" or t >= 2), "image shape is outside the v0.3 approved profile")
        if name == "embed_q8":
            return (n * (k // 32) * 34, (4 * t + 63) // 64 * 64, 4 * t * k)
        return (n * (k // 32) * 34, 4 * t * k, 4 * t * n)
    t = scalars[0]
    p = scalars[1] if len(scalars) > 1 else 0
    require(1 <= t <= 28 and p + t <= 131072, "attention/row shape is outside the approved profile")
    h, qkv, state = 4 * t * HIDDEN, 4 * t * KV_HEADS * DIM, 4 * (p + t) * KV_HEADS * DIM
    past, rope = 4 * p * KV_HEADS * DIM, 4 * t * DIM
    scores = 64 * HEADS * t * ((p + t + 15) // 16)
    return {
        "rms": (h, 4 * HIDDEN, h), "add": (h, h, h), "silu_mul": (4 * t * FFN,) * 3,
        "rope_q": (h, rope, h), "rope_k_append": (past, qkv, rope, state), "cache_append": (past, qkv, state),
        "attention_scores": (h, state, scores), "causal_softmax": (scores, scores),
        "attention_values": (scores, state, h),
    }[name]


def make_kernel(name, pointers, scalars, types, layouts, *, operation=None):
    signature = Signature(operation or name, tuple(types.split()), tuple(layouts.split()))
    return Kernel(signature, PREFIX + name, (BUFFER,) * pointers + (U32,) * scalars,
                  4, 16, FEATURES, lambda args: spans(name, args))


CATALOG = {item.symbol: item for item in (
    make_kernel("rms", 3, 1, "f32 f32 f32", "row-major vector row-major"),
    make_kernel("add", 3, 1, "f32 f32 f32", "row-major row-major row-major"),
    make_kernel("silu_mul", 3, 1, "f32 f32 f32", "row-major row-major row-major"),
    make_kernel("rope_q", 3, 1, "f32 f32 f32", "row-head rotary row-head"),
    make_kernel("rope_k_append", 4, 2, "f32 f32 f32 f32", "row-head row-head rotary row-head"),
    make_kernel("cache_append", 3, 2, "f32 f32 f32", "row-head row-head row-head"),
    make_kernel("attention_scores", 3, 2, "f32 f32 f32", "row-head row-head head-row-padded"),
    make_kernel("causal_softmax", 2, 2, "f32 f32", "head-row-padded head-row-padded"),
    make_kernel("attention_values", 3, 2, "f32 f32 f32", "head-row-padded row-head row-head"),
    make_kernel("embed_q8", 3, 3, "q8_0 i32 f32", "row-block32 vector row-major"),
    make_kernel("gemv_q8", 3, 3, "q8_0 f32 f32", "row-block32 row-major row-major", operation="project"),
    make_kernel("gemm_q8", 3, 3, "q8_0 f32 f32", "row-block32 row-major row-major", operation="project"),
)}


def load_images(root):
    manifest_path = root / "runtime" / "images.json"
    catalog = json.loads(checked(manifest_path, IMAGE_CATALOG))["entries"]
    require(set(catalog) == set(CATALOG), "incomplete image registry")
    images = {}
    for symbol, spec in catalog.items():
        path = manifest_path.parent / spec["path"]
        data = checked(path, spec["sha256"])
        require(len(data) == spec["payload_bytes"] and len(data) % 4 == 0 and spec["pc"] == 0,
                f"invalid image geometry for {symbol}")
        images[symbol] = (spec, data)
    return images


@dataclass(frozen=True)
class Weight:
    file_offset: int
    view: View


@dataclass(frozen=True)
class Step:
    operations: tuple
    commands: tuple
    tokens: int
    past: int
    io: dict
    layers: dict
    digest: str
    output_tiles: tuple = ()


def compile_operations(operations, capacities):
    capabilities = {owner: FEATURES for owner, _ in capacities}
    return lower(operations, CATALOG.values(), capacities, capabilities)


def view(owner, encoded):
    return View(owner, *encoded)


def kernel_command(owner, symbol, args):
    kernel = CATALOG[symbol]
    name = symbol.removeprefix(PREFIX)
    require(len(args) == len(kernel.kinds), f"wrong argument count for {symbol}")
    values = tuple(view(owner, map(int, arg[2:].split(":"))) if kind == BUFFER else int(arg[2:])
                   for kind, arg in zip(kernel.kinds, args, strict=True))
    ptrs = [value for value in values if isinstance(value, View)]
    destination = ptrs[-1]
    append = name in ("rope_k_append", "cache_append")
    require(destination.allocation != CONST and (destination.allocation == HISTORY) == append,
            f"kernel output role mismatch for {symbol}")
    if append:
        require((ptrs[0].allocation, ptrs[0].offset) == (destination.allocation, destination.offset),
                "KV append must retain the prefix at the same base")
    if name == "rms":
        require(ptrs[1].allocation == CONST, "RMS scale is not immutable")
    if name in ("embed_q8", "gemv_q8", "gemm_q8"):
        require(ptrs[0].allocation == CONST, "Q8 weights are not immutable")
    require(all(not overlaps(value, destination) for value in ptrs[int(append):-1]), f"alias in {symbol}")
    return Operation(owner, kernel.signature, values)


def decode_step(root, spec, capacities):
    path = root / spec["file"]
    require(path.parent == root, "plan path escaped its archive")
    data = checked(path, spec["sha256"])
    rows = data.decode("ascii").splitlines()
    require(rows[0] == "K2RT-V03-PLAN\t1", "unknown wire plan")
    declared, operations, launches = {}, [], Counter()
    for row in rows[1:]:
        kind, *fields = row.split("\t")
        if kind == "A":
            owner, arena, amount = map(int, fields)
            require(not operations and (owner, arena) not in declared, "late or repeated allocation declaration")
            declared[owner, arena] = amount
        elif kind == "K":
            pd, symbol, *args = fields
            kernel = CATALOG[symbol]
            require(len(args) == len(kernel.kinds) and all(
                arg.startswith("P:" if k == BUFFER else "U:") for arg, k in zip(args, kernel.kinds)),
                "unknown argument encoding")
            operations.append(kernel_command(int(pd), symbol, args))
            launches[symbol.removeprefix(PREFIX)] += 1
        elif kind == "C":
            pd, bank, offset, dst_pd, dst_bank, dst_offset, size = map(int, fields)
            require(dst_bank not in (CONST, HISTORY), "copy destination is immutable/persistent")
            operations.append(Copy(View(pd, bank, offset, size), View(dst_pd, dst_bank, dst_offset, size)))
        elif kind == "F" and not fields:
            operations.append(None)
        else:
            raise ValueError(f"unknown command {kind}")
    require(declared == capacities and ("launch_counts" not in spec or launches == spec["launch_counts"]),
            "plan/evidence mismatch")
    commands = compile_operations(operations, capacities)
    require(Counter(cmd.kernel.symbol.removeprefix(PREFIX) for cmd in commands if hasattr(cmd, "kernel")) == launches,
            "lowering changed archived image selection")
    io = {(owner, name): view(owner, arg) for owner, values in enumerate(spec["io"]) for name, arg in values.items()}
    for arg in io.values():
        check_view(arg, capacities)
    layers = {int(index): layer for index, layer in spec["layers"].items()}
    return Step(tuple(operations), commands, spec["symbols"]["T"], spec["symbols"]["P"], io, layers, spec["sha256"])


def load_plan(root, profile):
    location = root / profile
    manifest = json.loads(checked(location / "plan.json", PLANS[profile]))
    require(manifest["weights_sha256"] == WEIGHTS and manifest["device_enabled"] is False, "unexpected archive identity")
    capacities = {(owner, bank): size for owner, row in enumerate(manifest["arenas"])
                  for bank, size in enumerate(row) if size}
    steps = tuple(decode_step(location, spec, capacities) for spec in manifest["steps"])
    weights = tuple(Weight(spec["file_offset"], view(owner, arg))
                    for spec in manifest["weights"].values() for owner, arg in spec["destinations"])
    for weight in weights:
        check_view(weight.view, capacities)
    return capacities, steps, weights


def load_reference(root):
    reference = json.loads(checked(root / "run.json", REFERENCE))
    require(reference["weights_sha256"] == WEIGHTS and reference["backend"] == "direct_float64_oracle",
            "wrong independent reference")
    require(len(reference["calls"]) == len(CALL_HASHES), "unexpected reference length")
    for i, (call, expected) in enumerate(zip(reference["calls"], CALL_HASHES, strict=True)):
        require(call["archive"] == f"call-{i:02d}.npz", "unexpected reference path")
        checked(root / call["archive"], expected)
    return reference
