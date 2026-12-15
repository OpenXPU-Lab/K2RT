#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent Q6_K and Q8_K oracle and byte-for-byte host-source regression."""

from hashlib import sha256
import json
from pathlib import Path
from random import Random
from struct import pack, unpack_from
import subprocess
import sys


def f32(value):
    return unpack_from("<f", pack("<f", value))[0]


def oracle(weights, activations):
    if (len(weights), len(activations)) != (215040, 2336):
        raise ValueError("unexpected fixture extent")
    sums = bytearray()
    logits = bytearray()
    for row in range(128):
        acc = 0.0
        valid = True
        for block in range(8):
            w = weights[(row * 8 + block) * 210:(row * 8 + block + 1) * 210]
            start = block * 292
            x = unpack_from("<256b", activations, start + 4)
            scales = unpack_from("<16b", w, 192)
            total = 0
            for index, act in enumerate(x):
                half, at = divmod(index, 128)
                plane, lane = divmod(at, 32)
                ql = w[64 * half + (plane % 2) * 32 + lane]
                qh = w[128 + 32 * half + lane]
                code = ((ql >> (4 * (plane // 2))) & 15) + (((qh >> (2 * plane)) & 3) * 16) - 32
                total += act * code * scales[index // 16]
            sums.extend(pack("<i", total))
            d6 = unpack_from("<e", w, 208)[0]
            d8 = unpack_from("<f", activations, start)[0]
            valid &= abs(d6) < float("inf") and (d8 == 0 or 2**-60 <= abs(d8) <= 2**60)
            if valid:
                acc = f32(acc + f32(f32(d6 * d8) * f32(total)))
        logits.extend(pack("<f", acc) if valid else pack("<I", 0x7FC00000))
    return bytes(sums), bytes(logits)


def generated():
    rng = Random(196864)
    q8 = bytearray(2336)
    for block in range(8):
        start = block * 292
        d8 = (2**-60, -2**60, -0.0, -2**-60, 2**60, 2**-20, -2**-20, 0.5)[block]
        q8[start:start + 4] = pack("<f", d8)
        q8[start + 4:start + 260] = bytes(rng.randrange(256) for _ in range(256))
        q8[start + 260:start + 292] = bytes(rng.randrange(256) for _ in range(32))
    weights = bytearray(215040)
    half = (0x0001, 0x8001, 0x0000, 0x8000, 0x7BFF, 0xFBFF, 0x0400, 0x8400)
    for block in range(1024):
        start = block * 210
        weights[start:start + 208] = bytes(rng.randrange(256) for _ in range(208))
        weights[start + 208:start + 210] = pack("<H", half[(block // 8 + block) % len(half)])
    yield "edge-patterns", bytes(weights), bytes(q8)

    # q6 = -32, signed scale = -128, q8 = -128 gives the most negative legal dot.
    rails = bytes(192) + bytes([128]) * 16 + pack("<H", 0x3C00)
    q8_rails = pack("<f", 1.0) + bytes([128]) * 256 + bytes(32)
    yield "negative-int32-rail", rails * 1024, q8_rails * 8
    # The last column's q6 -31, scale -127 and q8 127 give a positive odd dot >2^24.
    rounding_q8 = pack("<f", 1.0) + bytes([127]) * 256 + bytes(32)
    round_rails = rails[:127] + bytes([16]) + rails[128:207] + bytes([129]) + rails[208:]
    yield "positive-int32-rounding", round_rails * 1024, rounding_q8 * 8

    weights[208:210] = pack("<H", 0x7C00)
    yield "nonfinite-d6", bytes(weights), bytes(q8)
    q8[0:4] = pack("<I", 0x00000001)
    yield "out-of-range-d8", bytes(weights), bytes(q8)


def fixtures(root):
    for label, directory in [("t02-step1", root)] + [(path.name, path) for path in sorted(root.glob("t02-step*"))]:
        names = [directory / f"{name}.bin" for name in ("raw", "q8", "sums", "y")]
        weight, activation, sums, y = (path.read_bytes() for path in names)
        expected = oracle(weight, activation)
        if expected != (sums, y):
            raise ValueError(f"independent oracle differs from pinned reference at {label}")
        yield label, weight, activation, sums, y
    for label, weight, activation in generated():
        yield label, weight, activation, *oracle(weight, activation)


def main():
    exe, out, ref = map(Path, sys.argv[1:])
    report = {}
    for label, weight, activation, sums, logits in fixtures(ref):
        case = out / label
        case.mkdir()
        files = [case / f"{key}.bin" for key in ("raw", "q8", "host-sums", "host-y")]
        files[0].write_bytes(weight)
        files[1].write_bytes(activation)
        subprocess.run([exe, *files], check=True)
        if (files[2].read_bytes(), files[3].read_bytes()) != (sums, logits):
            raise ValueError(f"host-source output differs at {label}")
        report[label] = {path.stem: sha256(path.read_bytes()).hexdigest() for path in files}
    (out / "host-proof.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"PASS {len(report)} cases, each with 1024 exact int32 block dots and 128 exact FP32 logits")


if __name__ == "__main__":
    main()
