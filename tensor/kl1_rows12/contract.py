# SPDX-License-Identifier: Apache-2.0
"""Physical FP32 rows, compact signed A8 and byte-exact CPU references."""
from dataclasses import dataclass
from math import copysign, floor, isfinite, ldexp
from struct import Struct, unpack


ADD, RMS, RELU = 1, 2, 4
INVALID_FP32, NORM_OVERFLOW = 1, 2
SHIFT_BIAS, ROW_WIDTH = 32, 128
F32, U32 = Struct("<f"), Struct("<I")
CLUSTERS, CORES = 4, 16
SYMBOLS = {"rows":"k2rt_rows12", "gather":"k2rt_gather12", "strided":"k2rt_strided12"}
BASES = (0x101000040, 0x202000080, 0x3030000c0, 0x404000100, 0x505000140)


@dataclass(frozen=True)
class Rows:
    m: int
    width: int
    shift_biased: int
    flags: int

    @property
    def pitch(self):
        return (self.m + 3) & ~3

    @property
    def groups(self):
        return self.width // 32

    @property
    def scalars(self):
        return self.m, self.width, self.shift_biased, self.flags

    @property
    def spans(self):
        return (self.m*ROW_WIDTH*4,)*3 + ((32+(self.groups-1)*self.pitch)*32,self.pitch*16)


@dataclass(frozen=True)
class Gather:
    m: int
    first: int
    count: int
    n: int

    @property
    def scalars(self):
        return self.m, self.first, self.count, self.n

    @property
    def spans(self):
        return self.m*ROW_WIDTH*4, ((self.count*self.n+15)&~15)*4

    @property
    def row_indices(self):
        return range(self.first,self.first+self.count)


@dataclass(frozen=True)
class Strided(Gather):
    stride: int

    @property
    def scalars(self):
        return (*super().scalars,self.stride)

    @property
    def row_indices(self):
        return range(self.first,self.first+self.count*self.stride,self.stride)


def physical(values, kind="rows"):
    values = tuple(values)
    if len(values) != (5 if kind == "strided" else 4) or any(type(x) is not int for x in values) or not 1 <= values[0] <= 32:
        raise ValueError("invalid row launch scalar count, type or height")
    if kind == "rows":
        m, width, bias, flags = values
        if width not in (32,64,128) or not (0 <= bias <= 63 and 0 <= flags <= 7):
            raise ValueError("row logical width, biased shift or flags")
        return Rows(*values)
    if kind in ("gather","strided"):
        m, first, count, n = values[:4]
        if not (0 <= first < m and 1 <= count <= m-first and 1 <= n <= ROW_WIDTH):
            raise ValueError("gather slice outside input")
        if kind == "strided":
            step = values[-1]
            if not 1 <= step <= 32 or first+(count-1)*step >= m:
                raise ValueError("strided gather row sequence outside input")
            return Strided(*values)
        return Gather(*values)
    raise ValueError("unknown row kernel")


def validate_addresses(shape, bases):
    spans = shape.spans
    views = []
    for address,size in zip(bases,spans,strict=True):
        if (type(address) is not int or not 0 < address < 1<<36 or address%64 or size%64
                or address>>32 != (address+size-1)>>32):
            raise ValueError("row GM address aperture, extent or alignment")
        views.append((address,address+size))
    inputs = 2 if isinstance(shape,Rows) else 1
    for i,left in enumerate(views):
        for j,right in enumerate(views):
            if i<j and j>=inputs and left[0]<right[1] and right[0]<left[1]:
                raise ValueError("row output aliases an operand")


def f32(value):
    try:
        return F32.unpack(F32.pack(value))[0]
    except OverflowError:
        return copysign(float("inf"),value)


def reciprocal(row):
    sums = [0.0] * 4
    for i, value in enumerate(row):
        j = i%4
        sums[j] = f32(sums[j]+f32(value*value))
    a = f32(f32(f32(f32(sums[0]+sums[1])+f32(sums[2]+sums[3])) / len(row)) + 2**-10)
    if not isfinite(a):
        return None
    r = F32.unpack(U32.pack(0x5f3759df-(U32.unpack(F32.pack(a))[0]>>1)))[0]
    for _ in range(3):
        left,right = f32(0.5*r),f32(a*r)
        r = f32(r*f32(1.5-f32(left*right)))
    return r


def reference(shape, *data):
    """Exact residual, compact code and status bytes, or raw FP32 gather bytes."""
    if isinstance(shape,Gather):
        (x,) = data
        if len(x) != shape.spans[0]:
            raise ValueError("gather source extent")
        logical = b"".join(x[r*512:r*512+shape.n*4] for r in shape.row_indices)
        return (logical.ljust(shape.spans[1],b"\0"),)
    x, skip = data
    if len(x) != shape.spans[0] or len(skip) != shape.spans[1]:
        raise ValueError("row source extent")
    y, q, metadata = (bytearray(size) for size in shape.spans[2:])
    for i in range(shape.m):
        row = unpack(f"<{shape.width}f",x[i*512:i*512+shape.width*4])
        bad = not all(map(isfinite,row))
        if shape.flags & ADD:
            residual = unpack(f"<{shape.width}f",skip[i*512:i*512+shape.width*4])
            row = tuple(f32(a+b) for a,b in zip(row,residual,strict=True))
            bad |= not all(map(isfinite,residual)) or not all(map(isfinite,row))
        index = i//4*64 + i%4*4
        if bad:
            U32.pack_into(metadata,index,INVALID_FP32)
            continue
        for j,value in enumerate(row):
            F32.pack_into(y,512*i+4*j,value)
        if shape.flags & RMS:
            r = reciprocal(row)
            if r is None:
                U32.pack_into(metadata,index,NORM_OVERFLOW)
                continue
            row = tuple(f32(value*r) for value in row)
        for j,value in enumerate(row):
            magnitude = floor(ldexp(abs(value),SHIFT_BIAS-shape.shift_biased)+0.5)
            code = -min(128,magnitude) if value < 0 else min(127,magnitude)
            q[32*(j//32*shape.pitch+i)+j%32] = (max(0,code) if shape.flags & RELU else code)&255
    return bytes(y),bytes(q),bytes(metadata)
