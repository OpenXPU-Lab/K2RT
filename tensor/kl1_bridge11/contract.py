# SPDX-License-Identifier: Apache-2.0
"""Physical launch and independent byte oracle for the KL1 activation bridge."""

from dataclasses import dataclass
from math import floor, isfinite, ldexp
from struct import Struct


A4, COMPACT, RELU = 1, 2, 4
DYNAMIC = frozenset(("dynamic", "dynamic_fast", "dynamic_max"))
CLUSTERS, CORES = 4, 16
F32, U32 = Struct("<f"), Struct("<I")
BASES = (0x101000040, 0x202000080, 0x3030000c0)


@dataclass(frozen=True)
class Shape:
    m: int
    k: int
    stride: int
    flags: int
    shift: int | None

    @property
    def groups(self):
        return self.k // 32

    @property
    def bits(self):
        return 4 if self.flags & A4 else 8

    @property
    def row_bytes(self):
        return 4 * self.bits

    @property
    def q(self):
        return 4 * ((self.m + 3) // 4)

    @property
    def pitch(self):
        return self.q if self.flags & COMPACT else 32

    @property
    def spans(self):
        return (((self.m - 1) * self.stride + self.k) * 4,
                ((self.groups - 1) * self.pitch + 32) * self.row_bytes,
                64 * (self.m if self.shift is None else self.groups))

    @property
    def scalars(self):
        return (self.m, self.k, self.stride, self.flags) if self.shift is None else (
            self.m, self.k, self.stride, self.shift, self.flags)


@dataclass(frozen=True)
class ScaleShape:
    m: int
    n: int

    @property
    def scalars(self):
        return self.m, self.n

    @property
    def spans(self):
        size = self.m * self.n * 4
        return size, self.m * 64, size


def physical(values, kind="fixed"):
    values = tuple(values)
    if kind == "rowscale":
        if len(values) != 2 or any(type(value) is not int for value in values):
            raise ValueError("row scale launch scalars")
        m, n = values
        if not (1 <= m <= 32 and 128 <= n <= 4096 and n % 128 == 0):
            raise ValueError("row scale geometry")
        return ScaleShape(m, n)
    if (kind not in DYNAMIC and kind not in ("fixed", "fast")
            or len(values) != (4 if kind in DYNAMIC else 5)
            or any(type(value) is not int for value in values)):
        raise ValueError("bridge launch scalars")
    m, k, stride, *option, flags = values
    shift = option[0] if option else None
    if not (1 <= m <= 32 and 32 <= k <= 1024 and k % 32 == 0 and m * (k // 32) <= 64
            and k <= stride <= 1 << 25 and stride % 128 == 0 and 0 <= flags <= 7
            and (shift is None or 0 <= shift <= 30)):
        raise ValueError("bridge geometry")
    return Shape(m, k, stride, flags, shift)


def validate_addresses(shape, bases):
    intervals = []
    for start, size in zip(bases, shape.spans, strict=True):
        if (type(start) is not int or start <= 0 or start % 64 or size % 64
                or start >> 32 != (start + size - 1) >> 32 or start >> 32 >= 16):
            raise ValueError("bridge GM aperture or alignment")
        intervals.append((start, start + size))
    intervals.sort()
    if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
        raise ValueError("bridge requires disjoint GM views")


def input_rows(shape, poison=False):
    """Deterministic FP32 rows, retaining signs, endpoints and exact ties."""
    shift = 0 if shape.shift is None else shape.shift
    values = [0x00000000, 0x80000000, 0x00000001, 0x807fffff, 0x7f7fffff, 0xff7fffff]
    for v in (0.5, -0.5, 1.5, -1.5, 6.5, -7.5, 126.5, -127.5, 128.5):
        word = U32.unpack(F32.pack(ldexp(v, shift)))[0]
        values.extend((word - 1, word, word + 1))
    rows = [[values[(row * 7 + col * 11) % len(values)] for col in range(shape.k)] for row in range(shape.m)]
    if shape.shift is None:
        for row, codes in enumerate(rows):
            if row % 5 == 0:
                codes[:] = [U32.unpack(F32.pack(ldexp((col % 29 - 14) / 2, row - 7)))[0] for col in range(shape.k)]
            elif row % 5 == 2:
                codes[:] = [0x80000000 | (1 + col % 31) if col & 1 else 1 + col % 17 for col in range(shape.k)]
            elif row % 5 == 3:
                codes[:] = [0] * shape.k
    if poison:
        rows[0][-1] = 0x7f800000
        rows[-1][0] = 0xffc01234
    return tuple(tuple(row) for row in rows)


def nearest(value, shift, max_positive, relu):
    if relu and value < 0:
        return 0
    amount = floor(ldexp(abs(value), -shift) + 0.5)
    return -min(max_positive + 1, amount) if value < 0 else min(max_positive, amount)


def reference(shape, words):
    """Expected packed X and status/scale bytes from the original FP32 data."""
    _, y_size, record_size = shape.spans
    packed, records = bytearray(y_size), bytearray(record_size)
    cap, relu = (1 << (shape.bits - 1)) - 1, bool(shape.flags & RELU)
    for row, row_words in enumerate(words):
        values = [F32.unpack(U32.pack(word))[0] for word in row_words]
        fixed = shape.shift is not None
        if not fixed:
            if any(not isfinite(value) for value in values):
                U32.pack_into(records, row * 64 + 4, 1)
                continue
            peak = max((max(value, 0.0) if relu else abs(value)) for value in values)
            power = next((p for p in range(-149, 128) if floor(ldexp(peak, -p) + 0.5) <= cap), 0) if peak else 0
            F32.pack_into(records, row * 64, ldexp(1.0, power))
        else:
            power = shape.shift
        for group in range(shape.groups):
            v = values[group * 32:(group + 1) * 32]
            if any(not isfinite(value) for value in v):
                offset = group * 64
                U32.pack_into(records, offset, U32.unpack_from(records, offset)[0] | (1 << row))
                continue
            codes = [nearest(value, power, cap, relu) for value in v]
            start = (group * shape.pitch + row) * shape.row_bytes
            if shape.bits == 8:
                data = bytes(code & 255 for code in codes)
            else:
                data = bytes((lo & 15) | ((hi & 15) << 4) for lo, hi in zip(codes[::2], codes[1::2], strict=True))
            packed[start:start + len(data)] = data
    return bytes(packed), bytes(records)
