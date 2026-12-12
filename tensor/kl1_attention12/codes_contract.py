# SPDX-License-Identifier: Apache-2.0
"""Physical output and an independent quantizer for fused CL attention."""

from dataclasses import dataclass
from math import floor, isfinite, ldexp
from struct import unpack_from

from .contract import F32, STRIDE, U32, WIDTH, Shape, physical


@dataclass(frozen=True)
class CodesShape:
    attention: Shape
    shift_biased: int

    @property
    def scalars(self):
        return *self.attention.scalars, self.shift_biased

    @property
    def spans(self):
        return self.attention.rows * STRIDE * F32.size, 32 * WIDTH, self.attention.rows * 64


def physical_codes(fields):
    fields = tuple(fields)
    if len(fields) != 4 or type(fields[3]) is not int or not 0 <= fields[3] <= 63:
        raise ValueError("attention codes require S, B, flags, shift_biased")
    return CodesShape(physical(fields[:3], "group"), fields[3])


def quantize(shape, fp32_rows):
    """Quantize a direct FP32 output row with half-away rounding and status."""
    x_bytes, y_bytes, status_bytes = shape.spans
    if len(fp32_rows) != x_bytes:
        raise ValueError("attention postprojection FP32 extent")
    packed, status = bytearray(y_bytes), bytearray(status_bytes)
    for row in range(shape.attention.rows):
        fp32 = unpack_from("<32f", fp32_rows, row * STRIDE * F32.size)
        if any(not isfinite(value) for value in fp32):
            U32.pack_into(status, row * 64, 1)
            continue
        for col, value in enumerate(fp32):
            amount = floor(ldexp(abs(value), 32 - shape.shift_biased) + 0.5)
            code = -min(128, amount) if value < 0 else min(127, amount)
            packed[row * WIDTH + col] = code & 255
    return bytes(packed), bytes(status)
