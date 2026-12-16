# SPDX-License-Identifier: Apache-2.0
"""Exercise pack and inverse plus analytic W8 products without a checkpoint."""
import ctypes as c
from pathlib import Path
import struct
import sys
import w5oracle


def check(condition, label):
    if not condition:
        raise ValueError(label)


def setup(path):
    dll = c.CDLL(str(path.resolve()))
    pack_types = [c.c_uint32, c.c_uint32] + [c.c_void_p, c.c_size_t] * 3
    for name in ("k2rt46_pack_q5k_w8", "k2rt46_unpack_q5k_w8",
                 "k2rt46_pack_q4k_out_w8", "k2rt46_unpack_q4k_out_w8"):
        function = getattr(dll, name)
        function.argtypes = pack_types
        function.restype = c.c_int
    return dll


def round_trip(dll, k, n, raw):
    w = c.create_string_buffer(k * n)
    h = c.create_string_buffer(k * n // 16)
    unpacked = c.create_string_buffer(len(raw))
    check(dll.k2rt46_pack_q5k_w8(k, n, raw, len(raw), w, len(w), h, len(h)) == 0, "pack")
    check(dll.k2rt46_unpack_q5k_w8(k, n, w, len(w), h, len(h), unpacked, len(unpacked)) == 0, "inverse")
    check(unpacked.raw == raw, "byte-exact raw round trip")
    return w, h, unpacked


def smoke(dll):
    k, n = 4096, 2048
    # Known first block: exercise both nibbles and arbitrary half-scale bit patterns.
    block = bytes(range(16)) + bytes([0x55] * 16 + [0xaa] * 16) + bytes([0xc3] * 128)
    raw = block * (k * n // 256)
    w, h, unpacked = round_trip(dll, k, n, raw)
    check(h.raw == block[:16] * (k * n // 256), "opaque headers")
    check(w.raw[:1024] == bytes([19]) * 512 + bytes([3]) * 512, "known panel zero")
    check(w.raw[1024:2048] == bytes([12]) * 512 + bytes([28]) * 512, "known panel one")
    header_before = h.raw
    raw_before = unpacked.raw
    original = w.raw
    pack = dll.k2rt46_pack_q5k_w8
    inverse = dll.k2rt46_unpack_q5k_w8
    check(pack(k, n, raw, len(raw) - 1, w, len(w), h, len(h)) == -1, "truncated source")
    check(pack(k, n, raw, len(raw), w, len(w), w, len(h)) == -1, "packed views alias")
    check(pack(k, n, None, len(raw), w, len(w), h, len(h)) == -1, "null source")
    check(w.raw == original and h.raw == header_before, "rejected pack modified outputs")
    w[len(w) - 1] = b"\x20"
    check(inverse(k, n, w, len(w), h, len(h), unpacked, len(unpacked)) == -1, "out-of-range W5 digit")
    check(unpacked.raw == raw_before, "rejected inverse modified raw")


def analytic(dll, k, n):
    # d=dmin=1, sc=1, min=2, unsigned codes 31 everywhere.
    header = struct.pack("<ee", 1, 1) + bytes([1]*4 + [2]*4 + [33]*4)
    raw = (header + bytes([255])*160) * (n*k//256)
    w, h, _ = round_trip(dll, k, n, raw)
    out = w5oracle.project(struct.pack("<f", 127)*k, w.raw, h.raw, k, n)
    check(out["p"] == struct.pack("<f", -127*31*32) * (n*k//32), "analytic P")
    check(out["y"] == struct.pack("<f", 127*29*k) * n, "analytic Y")
    check(out["q"] == bytes([129]) * (32*k), "analytic Q")


if __name__ == "__main__":
    lib = setup(Path(sys.argv[1]))
    smoke(lib)
    k, n = 4096, 2048
    data = bytes(range(144)) * (k*n//256)
    digits = c.create_string_buffer(k*n)
    header = c.create_string_buffer(k*n//16)
    restored = c.create_string_buffer(len(data))
    check(lib.k2rt46_pack_q4k_out_w8(k,n,data,len(data),digits,len(digits),header,len(header)) == 0, "Q4 pack")
    check(max(digits.raw) <= 15, "Q4 code range")
    undo = lib.k2rt46_unpack_q4k_out_w8
    check(undo(k,n,digits,len(digits),header,len(header),restored,len(data)) == 0, "Q4 inverse")
    check(data == restored.raw, "Q4 round trip")
    digits[0] = 16
    check(undo(k,n,digits,len(digits),header,len(header),restored,len(data)) == -1, "Q4 code overflow")
    check(data == restored.raw, "failed inverse must not modify its destination")
    analytic(lib, 2048, 12288)
    analytic(lib, 4096, 2048)
    print("Q5_K W8 pack, inverse, invalid spans and both full shapes passed")
