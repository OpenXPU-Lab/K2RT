"""Matched one-row encoding component for original, lean and radix images."""
from argparse import ArgumentParser
import json
from pathlib import Path
import struct

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Operation, Signature, check_launch
from .device_check import Arena, activation_input, activation_oracle, digest, require
from .triple_component import run_native


VARIANTS = ("encode", "encode-lean", "encode-radix", "short", "short-lean", "short-radix")


def specification(phase):
    symbol = "k2rt_matrix_" + phase.replace("-", "_")
    if phase == "scan":
        return symbol, 2, 1
    if phase == "short":
        return "k2rt_matrix_encode_short", 4, 3
    if phase.startswith("short-"):
        return symbol, 4, 3
    return symbol, 5, 4 if phase == "encode" else 5


def radix_reference(x, padded):
    import numpy as np

    _, _, _, stats, status = activation_oracle(x, padded, 1)
    b = int((x.view("<u4") & np.uint32(0x7fffffff)).max())
    high = np.float32(1) if not b or status else np.uint32(max(b, 0x08000000)).view(np.float32)
    low = np.float32(1) if not b or status else high * np.float32(1 / 256)
    combined = np.zeros(x.size, dtype="<i4") if status else np.rint(x * (np.float32(32512) / high)).astype("<i4")
    upper = (combined + 128) >> 8
    lower = np.maximum(-127, combined - upper * 256)
    ah = upper.astype("i1").tobytes() + bytes(padded - x.size)
    al = lower.astype("i1").tobytes() + bytes(padded - x.size)
    meta = np.repeat(high, 16).astype("<f4").tobytes() + np.repeat(low, 16).astype("<f4").tobytes()
    meta += struct.pack("<16I", status, *([0] * 15))
    return ah, al, meta, stats, status


def prepare(root, pd, phase, k, prezero):
    short = phase.startswith("short")
    require(phase in VARIANTS and k in (2048, 6144) and (not short or k == 2048) and prezero in (0, 1) and
            (not prezero or phase in ("encode-lean", "encode-radix")), "admitted tune case")
    physical = 32
    padded = physical * k
    fixture = "real" if k == 2048 else "synthetic"
    values = activation_input(root, 1, k, fixture)
    arena = Arena(pd)
    x = arena.add(values.tobytes())
    ah = arena.add(b"\xa4" * k + bytes([0 if prezero else 0x93]) * (padded - k))
    al = arena.add(b"\x5a" * k + bytes([0 if prezero else 0xb1]) * (padded - k))
    meta = arena.add(b"\xad" * 192)
    golden = radix_reference(values, padded) if phase.endswith("radix") else activation_oracle(values, padded, 2)
    out_hi, out_lo, out_meta, out_stats, status = golden
    writes = {ah: out_hi, al: out_lo, meta: out_meta}
    if short:
        work = [(phase, (x, ah, al, meta, k, physical, 2), (4 * k, padded, padded, 192))]
    else:
        stats = arena.add(b"\x96" * 4096)
        writes[stats] = out_stats
        encode_args = (x, stats, ah, al, meta, k, 1, physical, 2)
        if phase != "encode":
            encode_args += (prezero,)
        work = [("scan", (x, stats, k), (4 * k, 4096)),
                (phase, encode_args, (4 * k, 4096, padded, padded, 192))]
    initial = bytes(arena.bytes)
    for view, data in writes.items():
        arena.replace(view, data)
    plan = []
    for stage, arguments, spans in work:
        symbol, ptrs, ints = specification(stage)
        kernel = Kernel(Signature(symbol, (), ()), symbol, (BUFFER,) * ptrs + (U32,) * ints,
                        4, 16, frozenset(), lambda _, spans=spans: spans)
        check_launch(Operation(pd, kernel.signature, arguments), kernel, {(pd, 0): len(initial)})
        plan.append((stage, Launch(pd, kernel, arguments)))
    metrics = dict(variant=phase, k=k, logical_m=1, physical_m=physical, levels=2, prezero=prezero,
                   fixture=fixture, status=status, input_sha256=digest(values.tobytes()),
                   high_sha256=digest(out_hi), low_sha256=digest(out_lo), metadata_sha256=digest(out_meta))
    return initial, bytes(arena.bytes), arena.whole(), plan, metrics


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pd", type=int, choices=(0, 1))
    parser.add_argument("rounds", type=int, choices=range(1, 7))
    parser.add_argument("phase", choices=VARIANTS)
    parser.add_argument("k", type=int, choices=(2048, 6144))
    parser.add_argument("prezero", type=int, choices=(0, 1))
    parser.add_argument("provider_sha")
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    prepared = prepare(args.root, args.pd, args.phase, args.k, args.prezero)
    if args.cpu_only:
        print(json.dumps(dict(event="tune_cpu_pass", **prepared[-1], expected_sha256=digest(prepared[1]))))
    else:
        run_native(args.root, args.pd, args.rounds, args.provider_sha, *prepared, image_dir="tune", event="tune")


if __name__ == "__main__":
    main()
