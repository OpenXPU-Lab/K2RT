"""Prepare and check caller-owned row-major packed matrix fixtures on a CPU."""

from argparse import ArgumentParser
from math import isfinite
from operator import mul
from pathlib import Path
from struct import Struct, iter_unpack, pack, unpack


F32 = Struct("<f")
F16 = Struct("<e")
MODES = {16: (8, 8), 18: (8, 4), 19: (4, 4)}


def f32(value):
    return F32.unpack(F32.pack(value))[0]


def unit_q8(codes, n, k):
    """Give each signed INT8 weight block an exact unit binary16 scale."""
    if min(n, k) <= 0 or k % 32 or len(codes) != n * k:
        raise ValueError("expected signed row-major weights with complete K32 blocks")
    return b"".join(F16.pack(1) + codes[i : i + 32] for i in range(0, len(codes), 32))


def activation_codes(raw, m, k, mode, scale):
    """Quantize FP32 using the same explicit scale on every row and K block."""
    a_bits, _ = MODES[mode]
    scale = f32(scale)
    if min(m, k) <= 0 or k % 32 or len(raw) != 4 * m * k or not isfinite(scale) or scale <= 0:
        raise ValueError("invalid FP32 activation geometry or scale")
    limit = 1 << (a_bits - 1)
    values = tuple(value for (value,) in iter_unpack("<f", raw))
    if not all(isfinite(value) for value in values):
        raise ValueError("non-finite activation")
    values = [min(limit - 1, max(-limit, round(value / scale))) for value in values]
    return pack(f"{len(values)}b", *values)


def unpack_weights(raw, n, k, bits):
    """Read original GGML block ordering and preserve its signed scale."""
    groups = k // 32
    stride = 2 + bits * 4
    if bits not in (4, 8) or min(n, k) <= 0 or k % 32 or len(raw) != n * groups * stride:
        raise ValueError("packed weight length or geometry does not match")
    rows = []
    for ch in range(n):
        row = []
        for group in range(groups):
            offset = (ch * groups + group) * stride
            scale, = F16.unpack_from(raw, offset)
            if not isfinite(scale):
                raise ValueError("non-finite packed weight scale")
            payload = raw[offset + 2 : offset + stride]
            if bits == 8:
                codes = unpack("32b", payload)
            else:
                codes = tuple((x & 15) - 8 for x in payload) + tuple((x >> 4) - 8 for x in payload)
            row.append((scale, codes))
        rows.append(row)
    return rows


def reference(x, w, m, n, k, mode, scale=1.0, *, scale_dtype="f16"):
    """Compute exact K32 integer products and ordered FP32 group accumulation."""
    a_bits, w_bits = MODES[mode]
    scale = f32(scale)
    if min(m, k) <= 0 or len(x) != m * k or not isfinite(scale) or scale <= 0:
        raise ValueError("activation code length, geometry or scale does not match")
    if scale_dtype not in ("f16", "f32"):
        raise ValueError("weight scales require the f16 or f32 packing contract")
    storage = F16 if scale_dtype == "f16" else F32
    limit = 1 << (a_bits - 1)
    x = unpack(f"{len(x)}b", x)
    if min(x) < -limit or max(x) >= limit:
        raise ValueError("activation code is outside the selected signed format")
    rows = unpack_weights(w, n, k, w_bits)
    for i, row in enumerate(rows):
        for g, (weight_scale, weights) in enumerate(row):
            combined = weight_scale * scale
            try:
                folded, = storage.unpack(storage.pack(combined))
            except OverflowError as exc:
                raise ValueError(f"activation scale would overflow folded {scale_dtype}") from exc
            if not isfinite(folded):
                raise ValueError(f"non-finite folded {scale_dtype} scale")
            if scale_dtype == "f16" and folded != combined:
                raise ValueError("activation scale would round folded binary16")
            rows[i][g] = (folded, weights)
    output = bytearray()
    for r in range(m):
        groups = [x[i : i + 32] for i in range(r * k, (r + 1) * k, 32)]
        for row in rows:
            terms = (f32(sum(map(mul, a, weights)) * weight_scale)
                     for a, (weight_scale, weights) in zip(groups, row, strict=True))
            acc = next(terms)
            for term in terms:
                acc = f32(acc + term)
            output.extend(F32.pack(acc))
    return bytes(output)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, type=int, choices=MODES)
    for axis in ("m", "n", "k"):
        parser.add_argument("--" + axis, required=True, type=int)
    parser.add_argument("--activations", required=True, type=Path)
    parser.add_argument("--activation-format", choices=("codes", "f32"), default="codes")
    parser.add_argument("--activation-scale", type=float, default=1.0)
    parser.add_argument("--scale-dtype", choices=("f16", "f32"), default="f16")
    parser.add_argument("--weights", required=True, type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--write-reference", type=Path)
    action.add_argument("--check-output", type=Path)
    args = parser.parse_args()
    try:
        x = args.activations.read_bytes()
        w = args.weights.read_bytes()
        if args.activation_format == "f32":
            x = activation_codes(x, args.m, args.k, args.mode, args.activation_scale)
        y = reference(x, w, args.m, args.n, args.k, args.mode, args.activation_scale, scale_dtype=args.scale_dtype)
        if args.check_output is not None:
            if args.check_output.read_bytes() != y:
                raise ValueError("logical FP32 output differs from the ordered reference")
        else:
            with args.write_reference.open("xb") as f:
                f.write(y)
    except (ValueError, OverflowError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
