# SPDX-License-Identifier: Apache-2.0
"""Deterministic public 2048–6144–2048 synthetic two-projection fixture."""

from dataclasses import dataclass
from hashlib import shake_256
from math import fsum
from struct import Struct, pack, unpack

from compiler.v04.packed_residual15 import combine, f32, planar
from compiler.v04.paired_tiles15 import depth_chunks


EMBED, EXPAND = 2048, 6144
BLOCK = Struct("<BBBB")


def input_bytes():
    values = shake_256(b"flash15/deep-input").digest(EMBED * 2)
    return pack(f"<{EMBED}f", *(v / 32768 for v in unpack(f"<{EMBED}h", values)))


@dataclass(frozen=True)
class Matrix:
    k: int
    n: int
    mode: int
    fixture: bytes

    def items(self):
        half_range = 7 if self.mode == 18 else 63
        exponent = -8 if self.mode == 18 else -11
        for u, v, a, b in BLOCK.iter_unpack(self.fixture):
            i = u & 31
            j = (i + 1 + v % 31) & 31
            s = 2.0 ** (exponent + (u >> 6))
            val0 = a % (2 * half_range + 1) - half_range
            val1 = b % (2 * half_range + 1) - half_range
            yield i, j, val0, val1, s

    def ggml(self):
        block_size = 18 if self.mode == 18 else 34
        raw = bytearray(len(self.fixture) // BLOCK.size * block_size)
        for index, (i, j, a, b, s) in enumerate(self.items()):
            at = index * block_size
            raw[at:at + 2] = pack("<e", s)
            if self.mode == 18:
                block = bytearray(b"\x88" * 16)
                for channel, code in ((i, a), (j, b)):
                    block[channel % 16] ^= ((code + 8) ^ 8) << (4 * (channel // 16))
                raw[at + 2:at + block_size] = block
            else:
                raw[at + 2 + i] = a & 255
                raw[at + 2 + j] = b & 255
        return raw


def matrices(mode):
    if mode not in (16, 18):
        raise ValueError("deep fixture mode")
    return tuple(Matrix(k, n, mode, shake_256(label).digest((k // 32) * n * BLOCK.size))
                 for label, k, n in ((b"up-2048x6144", EMBED, EXPAND), (b"down-6144x2048", EXPAND, EMBED)))


def reference(matrix, exact_input, paired_input):
    """Replay each SDNN dot and the float64 mathematical output independently."""
    if len(exact_input) != matrix.k or len(paired_input) != matrix.k:
        raise ValueError("deep CPU oracle input extent")
    decoded = matrix.items()
    chunks = depth_chunks(matrix.k)
    scales, paired_blocks = [], []
    first = 0
    for depth in chunks:
        hi, lo, exponent = planar(paired_input[first:first + depth])
        scales.append(exponent)
        paired_blocks.append(tuple((hi[g:g + 32], lo[g:g + 32], exact_input[first + g:first + g + 32])
                                   for g in range(0, depth, 32)))
        first += depth
    exact, paired = [], []
    for _ in range(matrix.n):
        products, partials = [], []
        for exponent, blocks in zip(scales, paired_blocks, strict=True):
            high_sum, low_sum = 0.0, 0.0
            for high, low, real in blocks:
                i, j, a, b, w = next(decoded)
                products.append(fsum((real[i] * a, real[j] * b)) * w)
                high_sum = f32(high_sum + f32((high[i] * a + high[j] * b) * w))
                low_sum = f32(low_sum + f32((low[i] * a + low[j] * b) * w))
            partials.append(combine(high_sum, low_sum, exponent))
        total = partials[0]
        for contribution in partials[1:]:
            total = f32(total + contribution)
        exact.append(fsum(products))
        paired.append(total)
    return tuple(exact), tuple(paired)
