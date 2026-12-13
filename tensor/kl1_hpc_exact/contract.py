# SPDX-License-Identifier: Apache-2.0
"""Native FP32 nearest-even activation encoding for two existing SDNN contracts."""

from math import frexp, isfinite, ldexp
from struct import Struct, pack, pack_into, unpack

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, check_launch, overlaps

_U, _F = Struct("<I"), Struct("<f")


def word(x):
    return _U.unpack(_F.pack(x))[0]


def value(u):
    return _F.unpack(_U.pack(u))[0]


def biased(x, p):
    """Host simulation. The independent reference below uses Python round."""
    a, b, c = (word(x + value(((150 + p - 7 * d) << 23) | 0x400000)) for d in range(3))
    return a & 255, (b - (a << 7)) & 255, (c - (b << 7)) & 255


def pack_spans(args):
    m, g, log2 = args
    if (any(type(v) is not int for v in args) or m not in (1, 4) or g not in range(32, 193, 32)
            or log2 not in range(6) or (m * (g // 32) << log2) > 64):
        raise ValueError("expected M=1/4, K=1024..6144 by 1024, at most 64 CL workers")
    return m * g * 128, ((g - 1) * 4 * m + 32) * 32, m * (g // 32) * 64


PACK = Kernel(Signature("hpc_exact_pack", ("f32", "a8", "i32"), ("row-slice", "group-m-4x32")),
              "k2rt_hpc_exact_pack", (BUFFER,) * 3 + (U32,) * 3, 4, 16,
              frozenset({"kl1.cl4.core16"}), pack_spans)


def lower(pd, source, codes, metadata, scalars, extents):
    if overlaps(source, codes) or overlaps(source, metadata) or overlaps(codes, metadata):
        raise ValueError("activation pack requires disjoint storage")
    pack_spans(scalars)
    launch = Launch(pd, PACK, (source, codes, metadata, *scalars))
    check_launch(launch, PACK, extents)
    return launch


def packed_reference(raw, m, g):
    """Quantize using exact power-of-two scaling with binary64 and integer RNE."""
    extent, nbytes, meta = pack_spans((m, g, 0))
    if len(raw) != extent:
        raise ValueError("activation input byte extent")
    out, records = bytearray(nbytes), bytearray(meta)
    nslices, digits = g // 32, 3 if m == 4 else 2
    for index in range(m * nslices):
        token, stripe = divmod(index, nslices)
        x = unpack("<1024f", raw[4096 * index:4096 * (index + 1)])
        if not all(map(isfinite, x)):
            records[index * 64 + 4] = 1
            continue
        peak = max(map(abs, x))
        p = frexp(peak)[1] - 7 if peak else 0
        p += ldexp(peak, -p) >= 127.5
        if not -80 <= p <= 64:
            records[index * 64 + 4] = 1
            continue
        pack_into("<i", records, 64 * index, p)
        for i, v in enumerate(x):
            start = ((stripe * 32 + i // 32) * m + token) * 128 + (i % 32)
            previous = 0
            for d in range(digits):
                q = round(ldexp(v, 7 * d - p))
                delta = q - previous * 128
                if not -127 <= delta <= 127:
                    raise ArithmeticError("digit exceeds signed int8 contract")
                out[start + 32 * d] = delta & 255
                previous = q
    return bytes(out), bytes(records)


def fixture(label, m, g):
    """Device sentinels include both signs and binary32 neighbours of exact ties."""
    _, _, meta = pack_spans((m, g, 0))
    payload = bytearray()
    for index in range(meta // 64):
        p = (-80, -11, 0, 64, -5, 21)[index % 6]
        if label == "ties":
            words = [word(ldexp(127.25, p)), 0, 0x80000000, 1, 0x80000001, 0x7fffff, 0x807fffff]
            for d, top in enumerate((126, 16255, 2080767)):
                for n in (0, 1, 2, 3, 31, 32, 33, 62, 63, 64, 65, 126, top // 2, top - 1, top):
                    for sign in (1, -1):
                        w = word(ldexp(sign * (n + .5), p - 7 * d))
                        words.extend((w - 1, w, w + 1))
        elif label == "rails":
            p = min(p, 63)
            words = [0, 0x80000000] if index % 4 == 1 else [
                word(ldexp(sign * (n + .5), p)) for n in (63, 126, 127) for sign in (1, -1)]
        elif label == "invalid":
            sentinels = (0x7fc12345, 0xff800000, 0x7f800000, 1, 0x7f7fffff,
                         word(ldexp(64., -81)), word(ldexp(64., 65)), 0x7f800001)
            words = [sentinels[index % len(sentinels)], 0, 0x80000000]
        else:
            raise ValueError("unknown activation test vector")
        payload.extend(pack("<1024I", *((words * (1 + 1024 // len(words)))[:1024])))
    return bytes(payload)
