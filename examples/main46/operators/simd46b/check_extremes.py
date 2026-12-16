# SPDX-License-Identifier: Apache-2.0
"""Check SIMD fold against the original scalar host transport at moment extremes."""
import ctypes
from hashlib import sha256
import json
import random
import struct
import sys


def load(path):
    fold = ctypes.CDLL(path).fold_host
    fold.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint] * 2
    fold.restype = ctypes.c_int
    return fold


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def pack_header(d, dm, sc, mn):
    raw = bytearray(struct.pack("<ee", d, dm) + bytes(12))
    for g in range(4):
        raw[4+g] = sc[g] | ((sc[g+4] >> 4) << 6)
        raw[8+g] = mn[g] | ((mn[g+4] >> 4) << 6)
        raw[12+g] = (sc[g+4] & 15) | ((mn[g+4] & 15) << 4)
    return raw


def fixture(k, n):
    rng = random.Random(42046)
    blocks = k // 256
    activation = [
        [tuple(sign * 127 if i < 31 else sign * (111 + ((block+g) % 17))
               for i in range(32))
         for g, sign in enumerate(([1]*8 if block % 3 == 0 else [-1]*8 if block % 3 == 1 else [1,-1]*4))]
        for block in range(blocks)
    ]
    gains = [(1.0, -1.0, 0.0, 2**-5)[b % 4] for b in range(blocks)]
    header = [bytearray() for _ in range(32)]
    panel = bytearray()
    counter = dict(large=0, naive=0, opposite=0)
    for b, aq in enumerate(activation):
        dots_by_lane = []
        for lane in range(32):
            if lane == 0:
                digits = [(31,)*32] * 8
                sc, mn = [63]*8, [63]*8
            else:
                digits = [tuple(rng.choice((27, 29, 30, 31)) for _ in range(32)) for g in range(8)]
                sc, mn = [rng.randrange(56,64) for g in range(8)], [rng.randrange(64) for g in range(8)]
            dots = [sum(w*x for w,x in zip(wq,xq)) for wq,xq in zip(digits,aq)]
            dots_by_lane.append(dots)
            terms = [dot*s for dot,s in zip(dots,sc)]
            total = sum(terms)
            naive = 0.0
            for term in terms:
                naive = f32(naive + f32(term))
            counter["large"] += abs(total) > 2**24
            counter["naive"] += naive != f32(total)
            counter["opposite"] += min(terms) < 0 < max(terms)
            header[lane].extend(pack_header(1.0 if lane != 0 else 2**-24, (-1.0 if b % 2 else 0.5), sc, mn))
        for g in range(8):
            panel.extend(struct.pack("<32f", *(dots[g] for dots in dots_by_lane)))
    assert all(counter.values()), counter
    sums = [sum(group) for groups in activation for group in groups]
    aux = struct.pack(f"<{len(gains)}f{len(sums)}i", *gains, *sums)
    return bytes(panel)*(n//32), b"".join(header)*(n//32), aux.ljust((len(aux)+63)&~63,b"\0"), counter


def test(old, new, k, n):
    p, header, aux, counter = fixture(k,n)
    y = ctypes.create_string_buffer(n*4)
    got = ctypes.create_string_buffer(n*4)
    assert old(p,header,aux,y,k,n)
    assert new(p,header,aux,got,k,n)
    assert got.raw == y.raw
    return dict(k=k,n=n,words=n, y_sha256=sha256(y.raw).hexdigest(),**counter)


if __name__ == "__main__":
    old, new = map(load, sys.argv[1:])
    print(json.dumps({"status":"pass","cases":[test(old,new,k,n) for k,n in ((2048,12288),(4096,2048))]},indent=2))
