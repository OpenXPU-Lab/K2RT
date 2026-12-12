# SPDX-License-Identifier: Apache-2.0
"""Typed KL1 Q4_0 commands for a caller with a checked exclusive device lease."""

import ctypes as c
from hashlib import sha256
from math import isfinite
from struct import Struct

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, View, Wait, check_launch, overlaps
from examples.reuse13.q414_image_pins import IMAGE_PINS
from tensor.kl1_isa8.admission import admit_files


F16 = Struct("<e")
ENTRIES = {
    "fallback": ("kunlun-native-q4-fallback", "_Z25kunlun_native_q4_fallbackPfPKhPKtPKviiii"),
    "max": ("kunlun-native-q4-max", "_Z12quant_max_64PjPKvii"),
    "main": ("kunlun-native-q4-main", "_Z21quant_main_compact_64PaPfPjPKvPKjii"),
    "residual": ("kunlun-native-q4-residual", "_Z25quant_residual_compact_64PaPfPKfPKjS4_i"),
    "n32": ("kunlun-native-q4-n32", "_Z9next_bulkPfPKaS1_iiiiiiifffiPKtiPKf"),
    "n64": ("kunlun-native-q4", "_Z16next_bulk_n64_2dPfPKaS1_iiiiiiifffiPKtiPKf"),
    "sum": ("kunlun-native-q4-sum", "_Z14q4_sum_partialPfPKfPKtiiiiii"),
}

PACKER_SHA = "653c10ce7e16c0e4cbefc0961ead506f8fe9f54d31b4edbd78365ac6608e52d1"


ONE = 0x3f800000


TENSOR = frozenset({(128, 128), (128, 256), (256, 512)})


PARAMS_CL = {
    "fallback": (BUFFER,) * 4 + (U32,) * 4,
    "max": (BUFFER, BUFFER, U32, U32),
    "main": (BUFFER,) * 5 + (U32, U32),
    "residual": (BUFFER,) * 5 + (U32,),
    "sum": (BUFFER,) * 3 + (U32,) * 6,
}


PARAMS_MAC = (BUFFER,) * 3 + (U32,) * 11 + (BUFFER, U32, BUFFER)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(blob):
    return sha256(blob).hexdigest()


def lengths(k, n):
    need((k, n) in TENSOR, "reviewed Q4 geometry")
    return n * k // 2, n * (k // 32) * 2


def pack_n32(raw, k, n):
    """Independently read the provider's weight wire format from Q4_0 blocks."""
    w_span, s_span = lengths(k, n)
    groups = k // 32
    need(len(raw) == n * groups * 18, "source Q4_0 extent")
    packed = bytearray(w_span + s_span)
    for row in range(n):
        tile, lane = divmod(row, 32)
        for block in range(groups):
            start = (row * groups + block) * 18
            half, payload = raw[start:start + 2], raw[start + 2:start + 18]
            need(isfinite(F16.unpack(half)[0]), "nonfinite FP16 scale")
            panel = tile * groups + block
            scale = w_span + panel * 64 + lane * 2
            packed[scale:scale + 2] = half
            codes = tuple(o & 15 for o in payload) + tuple(o >> 4 for o in payload)
            for j in range(16):
                a, b = codes[2*j:2*j + 2]
                packed[panel * 512 + j * 32 + lane] = ((a - 8) & 15) | (((b - 8) & 15) << 4)
    return bytes(packed)


def community_packer(path):
    need(digest(path.read_bytes()) == PACKER_SHA, "original packer library identity")
    library = c.CDLL(str(path.resolve()))
    size = library.k2rt_reuse13_q4_size
    size.argtypes, size.restype = (c.c_int, c.c_int), c.c_size_t
    pack = library.k2rt_reuse13_q4_pack
    pack.argtypes = (c.c_void_p, c.c_size_t, c.c_void_p, c.c_size_t, c.c_int, c.c_int)
    pack.restype = c.c_int

    def check_pack(raw, k, n):
        expected = pack_n32(raw, k, n)
        need(size(k, n) == len(expected), "original packer extent")
        dst = c.create_string_buffer(len(expected))
        need(pack(dst, len(expected), raw, len(raw), k, n) == 1 and dst.raw == expected,
             "original packer and independent packed bytes differ")
        return dst.raw

    return check_pack


def spans(role, shape, scalars):
    k, n = shape
    w, scales = lengths(k, n)
    x, y, q, peaks = k * 4, n * 4, k * 4 + 1024, 2048
    partial = n * (k // 32) * 4
    contracts = {
        "fallback": ((k, n, 1, 0), (y, w, scales, x)),
        "max": ((k, 0), (peaks, x)),
        "main": ((k, 0), (q, x, peaks, x, peaks)),
        "residual": ((k,), (q, 64, x, peaks, peaks)),
        "n32": ((k, n, 1, 0, n, 2, 8, ONE, ONE, ONE, 1, 0), (partial, w, q, scales, 64)),
        "n64": ((k, n, 1, 0, n, 2, 8, ONE, ONE, ONE, 1, 0), (partial, w, q, scales, 64)),
        "sum": ((k, n, 1, 0, n, 1), (y, partial, scales)),
    }
    args, expected = contracts[role]
    need(scalars == args, "community Q4 scalar contract " + role)
    return expected


def kernel(role, shape, metadata):
    engine = metadata["engine"]
    need(engine == ("cl" if role in PARAMS_CL else "sdnn"), "kernel engine mismatch")
    kinds = PARAMS_CL.get(role, PARAMS_MAC)
    cores = 8 if role in ("fallback", "n32", "n64") else 16
    return Kernel(Signature("community_q4_" + role, (), ()), metadata["symbol"], kinds, 4, cores,
                  frozenset({"kl1." + engine}), lambda args: spans(role, shape, args), pointer_alignment=256)


def commands(pd, shape, kernels, slots, arm):
    k, n = shape
    x, y, w, scales, q, rest, p0, p1, params, partial = slots
    if arm == "cl":
        return (Launch(pd, kernels["fallback"], (y, w, scales, x, k, n, 1, 0)), Wait(pd))
    mac = "n32" if n % 256 else "n64"
    return (
        Launch(pd, kernels["max"], (p0, x, k, 0)),
        Launch(pd, kernels["main"], (q, rest, p1, x, p0, k, 0)),
        Launch(pd, kernels["residual"], (q, params, rest, p0, p1, k)),
        Wait(pd),
        Launch(pd, kernels[mac], (partial, w, q, k, n, 1, 0, n, 2, 8, ONE, ONE, ONE, 1, scales, 0, params)),
        Wait(pd),
        Launch(pd, kernels["sum"], (y, partial, scales, k, n, 1, 0, n, 1)),
        Wait(pd),
    )


def validate_schedule(schedule, allocated):
    spans = {}
    for a, b in allocated:
        key = a.owner, a.allocation
        need(key == (b.owner, b.allocation) and key not in spans and a.offset == 0
             and a.size >= 256 and b.offset > a.size and b.size >= 256, "malformed owner guard span")
        spans[key] = (a.size, b.offset)
    cap = {key: hi for key, (_, hi) in spans.items()}
    for cmd in schedule:
        if isinstance(cmd, Launch):
            check_launch(cmd, cmd.kernel, cap)
            ptrs = [p for p in cmd.arguments if isinstance(p, View)]
            for i, a in enumerate(ptrs):
                need(a.offset >= spans[a.owner, a.allocation][0], "kernel points into an owner guard")
                need(not any(overlaps(a, b) for b in ptrs[i + 1:]), "alias in producer contract")


def admit_image(directory, role):
    """Admit an external reviewed image using a trusted KL1 disassembly."""
    stem, symbol = ENTRIES[role]
    bin_path = directory / (stem + ".bin")
    elf_path = directory / (stem + ".linked.elf")
    listing = directory / (stem + ".objdump")
    need((directory / (stem + ".entry")).read_bytes() == (symbol + "\n").encode(),
         "external image entry identity")
    engine = "cl" if role in PARAMS_CL else "sdnn"
    admitted = admit_files(elf_path, listing, image=bin_path, engine=engine)
    need((admitted.image_sha256, admitted.elf_sha256) == IMAGE_PINS[role], "external image identity")
    raw = bin_path.read_bytes()
    need(digest(raw) == admitted.image_sha256, "external image changed after admission")
    extent = ((len(raw) + 255) & ~255) + 256
    need(extent <= 16384, "external image upload exceeds the KL1 limit")
    payload = raw.ljust(extent, b"\0")
    return dict(sha256=digest(payload), symbol=symbol, pc=0, engine=engine), payload


def stage_schedule(pd, shape, already_admitted, slots, arena_guards, arm):
    """Return one guarded projection to enqueue on the caller's owned session."""
    _, n = shape
    need(arm in ("cl", "sd") and pd in (0, 1), "unsupported Q4 engine or owner")
    roles = ("fallback",) if arm == "cl" else ("max", "main", "residual", "n32" if n % 256 else "n64", "sum")
    kernels = {role: kernel(role, shape, already_admitted[role][0]) for role in roles}
    schedule = commands(pd, shape, kernels, slots, arm)
    validate_schedule(schedule, arena_guards)
    return roles, schedule
