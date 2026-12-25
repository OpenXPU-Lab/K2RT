# SPDX-License-Identifier: Apache-2.0
"""Bounded little-endian GGUF v2/v3 index reader. Reads no tensor bytes on the metadata path.
Only callers holding a separately pinned full file may extract weight bytes.
"""
from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path
import struct

# GGML wire ID, K letters per block, wire bytes per block.
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136),
    # GGML block_iq1_m is 32 + 16 + 8 bytes. Directory extent only.
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
}
ITEM = {name: (width, size) for name, width, size in TYPES.values()}
FORMATS = {0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"B",10:"Q",11:"q",12:"d"}
HEADER_CAP = 128 << 20
MAX_I64 = (1 << 63) - 1

def check(ok, reason):
    if not ok:
        raise ValueError(reason)

def integer(x, lo=1, hi=MAX_I64):
    return type(x) is int and lo <= x <= hi

def extent(name, dims):
    check(type(name) is str and name in ITEM, "unsupported type")
    check(type(dims) in (list, tuple) and 1 <= len(dims) <= 4 and all(integer(x) for x in dims), "tensor extent")
    width, size = ITEM[name]
    check(dims[0] % width == 0, "row crosses block")
    b = (dims[0] // width) * size * math.prod(dims[1:])
    check(integer(b), "size overflow")
    return b

@dataclass(frozen=True)
class Tensor:
    name: str
    dims: tuple
    dtype: str
    offset: int
    size: int

@dataclass(frozen=True)
class Header:
    fields: dict
    tensors: tuple
    alignment: int
    data: int
    end: int
    header_sha256: str
    total: int
    prefix_only: bool

class Reader:
    def __init__(self, f):
        self.f = f
        self.i = 0
        self.sha = sha256()
        self.budget = 4_000_000

    def take(self, n):
        check(integer(n, 0, HEADER_CAP - self.i), "metadata limit")
        data = self.f.read(n)
        check(len(data) == n, "truncated metadata")
        self.i += n
        self.sha.update(data)
        return data

    def val(self, fmt):
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))[0]

    def string(self, limit, text=False):
        n = self.val("Q")
        check(integer(n, 0, limit), "string length")
        b = self.take(n)
        if text:
            v = b.decode("utf-8")
            check(v and "\0" not in v, "empty name or NUL")
            return v
        return b

    def value(self, t):
        if t in FORMATS:
            result = self.val(FORMATS[t])
            if t == 7:
                check(result in (0, 1), "boolean")
                result = bool(result)
            if type(result) is float:
                check(math.isfinite(result), "nonfinite metadata")
            return result
        if t == 8:
            return self.string(16 << 20).decode("utf-8")
        if t == 9:
            elem = self.val("I")
            n = self.val("Q")
            check(elem in FORMATS or elem == 8, "unsupported array element")
            check(integer(n, 0, self.budget), "array budget")
            self.budget -= n
            token_hash = sha256()
            if elem == 8:
                for _ in range(n):
                    raw = self.string(4 << 20)
                    token_hash.update(struct.pack("<Q", len(raw)))
                    token_hash.update(raw)
            else:
                raw = self.take(n * struct.calcsize("<" + FORMATS[elem]))
                if elem == 7:
                    check(all(x <= 1 for x in raw), "bool array")
                token_hash.update(raw)
            return {"type": elem, "count": n, "sha256": token_hash.hexdigest()}
        raise ValueError("unsupported KV type")

def parse(f, *, declared_size, available):
    check(integer(available, 24) and integer(declared_size, available), "file size")
    r = Reader(f)
    check(r.take(4) == b"GGUF" and r.val("I") in (2,3), "only LE v2/v3")
    nt, nk = r.val("Q"), r.val("Q")
    check(integer(nt, 1, 250000) and integer(nk, 0, 65536), "record count")
    meta = {}
    for _ in range(nk):
        key = r.string(65535, True)
        check(key not in meta, "duplicate metadata")
        meta[key] = r.value(r.val("I"))
    alignment = meta.get("general.alignment", 32)
    check(integer(alignment, 1, 1 << 20) and alignment & (alignment-1) == 0, "alignment")
    names = set()
    entries = []
    for _ in range(nt):
        name = r.string(63, True)
        check(name not in names, "duplicate tensor")
        names.add(name)
        rank = r.val("I")
        check(integer(rank, 1, 4), "rank")
        dims = tuple(r.val("Q") for _ in range(rank))
        kind = r.val("I")
        check(kind in TYPES, "unsupported tensor type")
        dtype = TYPES[kind][0]
        off = r.val("Q")
        check(integer(off, 0) and off % alignment == 0, "tensor alignment")
        entries.append((off, name, dims, dtype, extent(dtype, dims)))
    r.take((-r.i) % alignment)
    check(r.i <= available, "metadata prefix")
    out = []
    high = r.i
    for off, name, dims, dtype, size in sorted(entries):
        start = r.i + off
        check(start >= high and start + size <= declared_size, "alias or truncated tensor")
        high = start + size
        out.append(Tensor(name,dims,dtype,start,size))
    check(declared_size - high < alignment, "unexplained suffix")
    return Header(meta,tuple(out),alignment,r.i,high,r.sha.hexdigest(),declared_size,available < declared_size)

def read_header(path, *, header_only_total=None):
    path = Path(path)
    check(path.is_file() and not path.is_symlink(), "regular file")
    with path.open("rb") as f:
        f.seek(0,2)
        n = f.tell()
        f.seek(0)
        if header_only_total is not None:
            check(integer(header_only_total,n+1), "partial size")
        return parse(f, declared_size=n if header_only_total is None else header_only_total,available=n)

def checked_set(headers):
    check(headers and type(headers) in (tuple,list), "shards")
    seen = {}
    total = sum(len(v.tensors) for v in headers)
    for i,h in enumerate(headers):
        fields = h.fields
        for name, want in (("split.no",i),("split.count",len(headers)),("split.tensors.count",total)):
            if len(headers)==1 and name not in fields:
                continue
            check(type(fields.get(name)) is int and fields[name]==want,"split key")
        for t in h.tensors:
            check(t.name not in seen,"duplicate across files")
            seen[t.name] = (i,t)
    return seen

def byte_range(tensor, first_row, count):
    check(isinstance(tensor, Tensor) and len(tensor.dims)==2, "matrix")
    check(integer(first_row,0) and integer(count) and first_row + count <= tensor.dims[1], "row interval")
    row = extent(tensor.dtype, tensor.dims[:1])
    check(extent(tensor.dtype, tensor.dims) == tensor.size and integer(tensor.offset,0),"row range")
    return tensor.offset+first_row*row, count*row
