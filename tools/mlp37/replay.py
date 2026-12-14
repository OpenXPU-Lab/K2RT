# SPDX-License-Identifier: Apache-2.0
"""Reconstruct or verify the Q4_0 W13 M1 MLP on the CPU."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import struct

import numpy as np


H, I = 3584, 18944
WEIGHT_BYTES = I * (H // 32) * 18
INPUT_LENGTHS = {"g": WEIGHT_BYTES, "u": WEIGHT_BYTES, "d": WEIGHT_BYTES, "x": 4 * H}
PEAK_LENGTHS = {"h0": 256, "h1": 256, "i0": 1216, "i1": 1216}


def describe(data):
    return {"bytes": len(data), "sha256": sha256(data).hexdigest()}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def body(path, length):
    require(path.is_file() and path.stat().st_size == length, f"incorrect extent for {path}")
    with path.open("rb") as source:
        data = source.read(length + 1)
    require(len(data) == length, f"extent changed while reading {path}")
    return data


def load_inputs(directory, pins):
    values = {key: body(directory / (key + ".bin"), size) for key, size in INPUT_LENGTHS.items()}
    require(all(describe(values[key])["sha256"] == pin
                for key, pin in zip(INPUT_LENGTHS, pins, strict=True)), "input SHA-256 mismatch")
    return values


def f32_vector(data):
    row = np.frombuffer(data, dtype="<f4")
    require(np.isfinite(row).all(), "nonfinite FP32 vector")
    return row


def make_plane(vector):
    peaks = np.max(np.abs(vector.reshape(-1, 64)), axis=1)
    peak = float(np.max(peaks)) or 1.0
    peak_bits, = struct.unpack("<I", struct.pack("<f", peak))
    require(0x02fe0001 <= peak_bits <= 0x7f7ffffe, "peak outside W13 FP32 range")
    scale, inverse = np.float32(peak / 127), np.float32(127 / peak)
    require(np.isfinite(scale) and scale > 0 and np.isfinite(inverse), "unsafe W13 peak")
    scaled = np.multiply(vector, inverse)
    bias = np.where(scaled >= 0, np.float32(0.5), np.float32(-0.5))
    digits = np.clip(np.trunc(np.add(scaled, bias)), -127, 127).astype(np.int8)
    return peaks, peak, scale, digits


def encode(data, prefix):
    vector = f32_vector(data)
    require(vector.size == (H if prefix == "h" else I), "invalid encoder size")
    p0, max0, a0, q0 = make_plane(vector)
    residual = np.subtract(vector, np.multiply(q0.astype(np.float32), a0))
    p1, max1, a1, q1 = make_plane(residual)
    q = np.zeros((2, vector.size // 32, 64), dtype=np.int8)
    q[0, :, :32], q[1, :, :32] = q0.reshape(-1, 32), q1.reshape(-1, 32)
    stages = {
        prefix + "0": p0.astype("<f4").tobytes(),
        prefix + "1": p1.astype("<f4").tobytes(),
        prefix + "q": q.tobytes() + bytes(1024),
        prefix + "r": residual.astype("<f4").tobytes(),
        prefix + "params": struct.pack("<4f48x", a0, a1, max0, max1),
    }
    return stages, q, (a0, a1)


def project(raw, q, scales, n):
    groups = q.shape[1]
    tile_bytes = 32 * groups * 18
    require(len(raw) == n * groups * 18 and n % 32 == 0, "invalid projection geometry")
    p = np.empty((n // 32, groups, 32), dtype="<f4")
    y = np.empty((n // 32, 32), dtype="<f4")
    packed_codes, packed_scales = sha256(), sha256()
    planes = q[:, :, :32].astype(np.int16)
    view = memoryview(raw)
    for tile, start in enumerate(range(0, len(raw), tile_bytes)):
        blocks = np.frombuffer(view[start:start + tile_bytes], dtype=np.uint8).reshape(32, groups, 18)
        half = blocks[..., :2].copy().view("<u2")[..., 0]
        code = np.concatenate((blocks[..., 2:] & 15, blocks[..., 2:] >> 4), axis=2)
        wire = (code[..., ::2] | (code[..., 1::2] << 4)) ^ 0x88
        packed_codes.update(wire.transpose(1, 2, 0).tobytes())
        packed_scales.update(half.T.tobytes())
        scale = np.where(half == 0x8000, 0, half).astype("<u2").view("<f2").astype(np.float32)
        require(np.isfinite(scale).all(), "nonfinite GGUF scale")
        weights = code.astype(np.int16) - 8
        d0, d1 = (np.sum(np.multiply(weights, plane), axis=2, dtype=np.int32) for plane in planes)
        a0, a1 = scales
        combined = np.add(np.multiply(d0.astype(np.float32), a0), np.multiply(d1.astype(np.float32), a1))
        p[tile] = np.multiply(combined, scale).T
        # K32 terms are rounded and left-folded in increasing order, starting at +0.
        ordered = np.concatenate((np.zeros((1, 32), dtype=np.float32), p[tile]))
        y[tile] = np.cumsum(ordered, axis=0, dtype=np.float32)[-1]
    packed = {
        "w": {"bytes": n * groups * 16, "sha256": packed_codes.hexdigest()},
        "s": {"bytes": n * groups * 2, "sha256": packed_scales.hexdigest()},
    }
    require(np.isfinite(p).all() and np.isfinite(y).all(), "nonfinite projection")
    return p.tobytes(), y.tobytes(), packed


def silu_product(gate, up):
    """Vector FP32 replay of the declared SiLU approximation and a separate FP64 check."""
    g, u = map(f32_vector, (gate, up))
    bits = g.view("<u4")
    magnitude = bits & 0x7fffffff
    negative = (bits >> 31) != 0
    absolute = magnitude.view("<f4")
    output = np.empty_like(g)
    small = magnitude < 0x01000000
    linear = ~small & (magnitude <= 0x33000000)
    saturated = np.where(negative, g <= -112, g >= 20)
    formula = ~(small | linear | saturated)

    # At the smallest magnitudes, the sign of the non-linear correction
    # resolves ties in the half-magnitude representation.
    half_words = (magnitude[small] >> 1) + ((magnitude[small] & 1) & ~negative[small])
    output.view("<u4")[small] = (bits[small] & 0x80000000) | half_words
    output[linear] = np.multiply(g[linear], np.float32(0.5))
    output[saturated] = np.where(negative[saturated], np.float32(-0.0), g[saturated])

    x = absolute[formula]
    magic = np.float32(12582912)
    biased_power = magic + x * np.float32(1.4426950408889634)
    power = (biased_power - magic).astype(np.int32)
    p = power.astype(np.float32)
    remainder = (p * np.float32(0.693145751953125) - x) + p * np.float32(1.428606765330187e-6)
    series = np.full_like(x, np.float32(1 / 40320))
    for inverse_factorial in (1 / 5040, 1 / 720, 1 / 120, 1 / 24, 1 / 6, 1 / 2, 1, 1):
        series = series * remainder + np.float32(inverse_factorial)
    exp_neg = np.where(power < 26, np.ldexp(series, -power), np.float32(0))
    denominator = np.float32(1) + exp_neg
    reciprocal = (0x7ef311c3 - denominator.view("<u4")).view("<f4")
    for _ in range(4):
        reciprocal = reciprocal * (np.float32(2) - denominator * reciprocal)
    reciprocal[denominator == 1] = 1
    output[formula] = np.where(negative[formula], -np.ldexp((x * series) * reciprocal, -power),
                               x * reciprocal)
    kernel = np.multiply(output, u)

    e = np.exp(-np.abs(g.astype(np.float64)))
    sigmoid = np.where(g >= 0, 1 / (1 + e), e / (1 + e))
    mathematical = np.multiply((g * sigmoid).astype("<f4"), u)
    require(np.isfinite(kernel).all(), "nonfinite SiLU product")
    return kernel.astype("<f4").tobytes(), mathematical.astype("<f4").tobytes()


def compute(raw, z_readback=None):
    stages, q, scales = encode(raw["x"], "h")
    stages["gp"], stages["g"], gate_weights = project(raw["g"], q, scales, I)
    stages["up"], stages["u"], up_weights = project(raw["u"], q, scales, I)
    stages["z"], math = silu_product(stages["g"], stages["u"])
    z = stages["z"] if z_readback is None else z_readback
    down, q, scales = encode(z, "i")
    stages.update(down)
    stages["dp"], stages["y"], down_weights = project(raw["d"], q, scales, H)
    packed = {role + key: record
              for role, data in (("g", gate_weights), ("u", up_weights), ("d", down_weights))
              for key, record in data.items()}
    return stages, packed, math, z


def arithmetic_comparison(actual, expected):
    a, b = map(f32_vector, (actual, expected))
    wa, wb = a.view("<u4"), b.view("<u4")
    oa, ob = (np.where(word >> 31, ~word, word | 0x80000000).astype(np.int64)
              for word in (wa, wb))
    return {
        "words": a.size,
        "different_words": int(np.count_nonzero(wa != wb)),
        "max_ulp": int(np.max(np.abs(oa - ob))),
        "max_abs": float(np.max(np.abs(a.astype(np.float64) - b))),
    }


def compare_objects(directory, stages, peak_poison):
    results = {}
    for key, expected in stages.items():
        data = body(directory / (key + ".bin"), PEAK_LENGTHS.get(key, len(expected)))
        observed = np.frombuffer(data[:len(expected)], dtype="<u4")
        target = np.frombuffer(expected, dtype="<u4")
        differences = np.flatnonzero(observed != target)
        status = {
            "word_differences": int(differences.size),
            "observed": describe(data),
            "reference": describe(expected),
        }
        if differences.size:
            index = int(differences[0])
            status["first_difference"] = [index, f"{observed[index]:08x}", f"{target[index]:08x}"]
        if key in PEAK_LENGTHS:
            tail = data[len(expected):]
            status["peak_tail_match"] = tail == struct.pack("<I", peak_poison[key]) * (len(tail) // 4)
        results[key] = status
    passed = all(not status["word_differences"] and status.get("peak_tail_match", True)
                 for status in results.values())
    return results, passed


def u32(value):
    try:
        word = int(value, 0)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected a decimal or 0x-prefixed 32-bit word") from exc
    if not 0 <= word <= 0xffffffff:
        raise argparse.ArgumentTypeError("word is outside U32")
    return word


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--input-sha", nargs=4, required=True, metavar=("G", "U", "D", "X"))
    parser.add_argument("--objects", type=Path, help="full unguarded device readback bodies")
    parser.add_argument("--peak-poison", nargs=4, type=u32, metavar=("H0", "H1", "I0", "I1"))
    args = parser.parse_args()
    if args.objects is None and args.peak_poison is not None:
        parser.error("--peak-poison requires --objects")
    if args.objects is not None and args.peak_poison is None:
        parser.error("--objects requires the four independent --peak-poison words")
    if any(re.fullmatch("[0-9a-f]{64}", pin) is None for pin in args.input_sha):
        parser.error("--input-sha expects four lowercase SHA-256 values")
    if not np.little_endian:
        parser.error("the reference requires a little-endian host")
    try:
        raw = load_inputs(args.inputs, args.input_sha)
        observed_z = body(args.objects / "z.bin", I * 4) if args.objects else None
        stages, packed, math, down_input = compute(raw, observed_z)
        report = {
            "schema": "k2rt.mlp37.public-reference.v1",
            "inputs": {key: describe(data) for key, data in raw.items()},
            "packed_weight_references": packed,
            "down_reference_input": describe(down_input),
            "silu_vs_fp64_formula_rounded_in_two_stages": arithmetic_comparison(down_input, math),
        }
        passed = True
        if args.objects:
            poison = dict(zip(PEAK_LENGTHS, args.peak_poison, strict=True))
            report["buffers"], passed = compare_objects(args.objects, stages, poison)
            report["passed"] = passed
        else:
            report["references"] = {key: describe(data) for key, data in stages.items()}
    except (ValueError, OSError, FloatingPointError) as exc:
        parser.exit(1, f"MLP reference rejected: {exc}\n")
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
