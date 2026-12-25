# SPDX-License-Identifier: Apache-2.0
"""Deterministic original-layout operands and an independent fold oracle."""

from hashlib import shake_256
from struct import Struct

from compiler.v04.mac14_fold import DEPTH, product_spans, reduce_spans


F32 = Struct("<f")
TERMS = ((0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (1, 2), (2, 1), (2, 2))


def fp(value):
    return F32.unpack(F32.pack(value))[0]


def reference(n, terms, partial, a_meta, w_meta):
    """Match each independent FP32 multiplication, the term order and fold order."""
    reduce_spans((n, terms))
    a = [fp(F32.unpack_from(a_meta, plane * 64)[0] / 127) for plane in range(3)]
    w = [fp(F32.unpack_from(w_meta, plane * 64)[0] / 127) for plane in range(3)]
    coefficients = [fp(a[left] * w[right]) for left, right in TERMS[:terms]]
    result = bytearray()
    for col in range(n):
        folds = []
        for fold in range(3):
            order = []
            for (left, right), factor in zip(TERMS[:terms], coefficients, strict=True):
                index = ((fold * 3 + left) * 3 + right) * n + col
                order.append(fp(factor * F32.unpack_from(partial, index * 4)[0]))
            value = order[0]
            for following in order[1:]:
                value = fp(value + following)
            folds.append(value)
        result += F32.pack(fp(fp(folds[0] + folds[1]) + folds[2]))
    return bytes(result)


def fixture(n, terms):
    activation_bytes, weight_bytes, partial_bytes = product_spans((n,))

    def values(tag, *key):
        return tuple(byte % 255 - 127 for byte in shake_256(tag + bytes(key)).digest(DEPTH))

    def codes(row):
        return bytes(item & 255 for item in row)

    rows = {(plane, fold): values(b"fold-a", plane, fold) for plane in range(3) for fold in range(3)}
    palettes = {(plane, fold): [values(b"fold-w", plane, fold, key) for key in range(16)]
                for plane in range(3) for fold in range(3)}
    for fold in range(3):
        peak = -127 if fold == 1 else 127
        rows[0, fold] = (peak,) * DEPTH
        # Large odd dot products and opposite signs expose a separate FP32 conversion per fold.
        palettes[0, fold][0] = (126 - fold,) + (127,) * (DEPTH - 1)
        palettes[0, fold][1] = (-126 + fold,) + (-127,) * (DEPTH - 1)
    indexes = [((col * 5) ^ (col >> 4) ^ (col >> 9)) & 15 for col in range(n)]
    activation = b"".join(codes(row) for row in rows.values()).ljust(activation_bytes, b"\0")
    encoded = {key: tuple(map(codes, draws)) for key, draws in palettes.items()}
    weights = b"".join(encoded[plane, fold][index] for plane in range(3) for index in indexes for fold in range(3))
    partial = bytearray()
    for fold in range(3):
        for left in range(3):
            a = rows[left, fold]
            for right in range(3):
                dots = [F32.pack(sum(x * y for x, y in zip(a, weight, strict=True))) for weight in palettes[right, fold]]
                partial.extend(b"".join(dots[index] for index in indexes))
    if len(weights) != weight_bytes or len(partial) != partial_bytes:
        raise ValueError("fold fixture physical size")
    a_meta = b"".join(F32.pack(value) * 16 for value in (19.0, 1.734375, 0.03125))
    w_meta = b"".join(F32.pack(value) * 16 for value in (15.125, 2.47, 0.125))
    partial = bytes(partial)
    return activation, weights, a_meta, w_meta, partial, reference(n, terms, partial, a_meta, w_meta)


def diagonal(n, xdnn):
    """Extract the selected partials from an original stacked physical result."""
    pitch = 9 * n * 4
    raw = memoryview(xdnn)[64:]
    if len(raw) != 32 * pitch:
        raise ValueError("original stacked product span")
    result = bytearray()
    for fold in range(3):
        for plane in range(3):
            row = raw[(plane * 3 + fold) * pitch: (plane * 3 + fold + 1) * pitch]
            result.extend(b"".join(row[i:i + 4] for i in range(fold * 4, pitch, 3 * 4)))
    return bytes(result)
