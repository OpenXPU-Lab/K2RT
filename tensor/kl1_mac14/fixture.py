# SPDX-License-Identifier: Apache-2.0
"""Compact deterministic raw INT8 controls with an integer oracle."""

from hashlib import shake_256
from struct import pack

from compiler.v04.mac14 import ROWS, TILE, product_spans


def fixture(n, k, stress=False):
    product_spans((n, k))

    def signed_codes(label):
        raw = shake_256(label).digest(k)
        return tuple(byte % 255 - 127 for byte in raw)

    rows = [signed_codes(b"mac14-a" + bytes([i])) for i in range(ROWS)]
    palette = [signed_codes(b"mac14-w" + bytes([i])) for i in range(32)]
    if stress:
        rows[0] = (127,) * k
        rows[1] = (-127,) * k
        palette[0] = (126,) + (127,) * (k - 1)
        palette[1] = (-126,) + (-127,) * (k - 1)
    indexes = [((col * 19) ^ (col >> 4) ^ (col >> 9)) & 31 for col in range(n)]
    source = [bytes(code & 255 for code in line) for line in palette]
    a = b"".join(bytes(code & 255 for code in row) for row in rows) + bytes((TILE - ROWS) * k)
    w = b"".join(source[index] for index in indexes)
    expected = []
    for row in rows:
        dots = [pack("<f", sum(q * weight for q, weight in zip(row, weights, strict=True))) for weights in palette]
        expected.extend(dots[index] for index in indexes)
    return a, w, b"".join(expected)
