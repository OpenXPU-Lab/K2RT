# SPDX-License-Identifier: Apache-2.0
"""Numerical sentinels for EW per-column FP32 scaling and accumulation."""

from hashlib import sha256
from struct import pack, unpack

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, check_launch, overlaps


ROWS = (32, 128)


def spans(args):
    rows, direct = args
    if type(rows) is not int or type(direct) is not int or rows not in ROWS or direct not in (0, 1):
        raise ValueError("EW rounding probe requires 32/128 rows and one reviewed arithmetic mode")
    return rows * 128, rows * 64, rows * 64


PROBE = Kernel(Signature("hpc_dense_ew_fma", ("f32", "f32", "f32"), ("dot-old-row16", "row16", "row16")),
               "k2rt_hpc_dense_ew_fma", (BUFFER,) * 3 + (U32,) * 2, 4, 8,
               frozenset({"kl1.sdnn"}), spans)


def lower(pd, input_view, scale_view, output_view, rows, direct, capacities):
    views = input_view, scale_view, output_view
    if any(overlaps(a, b) for i, a in enumerate(views) for b in views[i+1:]):
        raise ValueError("EW rounding probe operands overlap")
    launch = Launch(pd, PROBE, (*views, rows, direct))
    check_launch(launch, PROBE, capacities)
    return launch


def digest(raw):
    return sha256(raw).hexdigest()


def fp32(value):
    return unpack("<f", pack("<f", value))[0]


def fixture(rows):
    spans((rows, 0))
    # These magnitudes fit a K32 INT8 dot, and scales are exact FP16 values.
    fp16 = (1.9990234375, 1.4384765625, 0.87158203125, 0.327392578125) * 4
    dots = tuple(float((500001 - 97*r - 317*c) * (-1 if (r+c) % 2 else 1))
                 for r in range(rows) for c in range(16))
    mesh = fp16 * rows
    offsets = tuple(fp32(-fp32(dot * factor) + (0.125 if index % 5 == 0 else 0.0))
                    for index, (dot, factor) in enumerate(zip(dots, mesh, strict=True)))
    return pack(f"<{len(dots)*2}f", *dots, *offsets), pack(f"<{len(mesh)}f", *mesh)


def references(source, scales, rows):
    if (len(source), len(scales)) != spans((rows, 0))[:2] or scales[:64] * rows != scales:
        raise ValueError("EW rounding probe fixture or coefficient broadcast layout")
    plane = rows * 64
    dots = unpack(f"<{rows*16}f", source[:plane])
    old = unpack(f"<{rows*16}f", source[plane:])
    scale = unpack(f"<{rows*16}f", scales)
    pairs = tuple(zip(dots, old, scale, strict=True))
    return {"separate": pack(f"<{rows*16}f", *(fp32(dot * factor) + carry for dot, carry, factor in pairs)),
            "fused": pack(f"<{rows*16}f", *(dot * factor + carry for dot, carry, factor in pairs))}
