# SPDX-License-Identifier: Apache-2.0
"""Typed resident lowering for the verified certified-peak E encoding route."""

from itertools import combinations
from struct import unpack_from

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, View, check_launch, overlaps
from tensor.kl1_hpc_rms import contract as rms

from .contract import SHIFTS, references


IMAGE_PINS = {
    "partial": "86837bb0d34caa8a8100ca3bd62de01b5ab5aa170f86e3ff17d7e236047e1ddb",
    "encode": "39f5aa22510dded8f2f1607ff62f096582908f596fe8910ee28414b73ece6cbc",
}
CAPS = frozenset({"kl1.cl4.core16"})


def spans(shape):
    fields = tuple(shape)
    rms.require(all(type(x) is int for x in fields) and fields == (1, 2048), "qualified RMS shape M1 K2048")
    return rms.ROW.size, rms.ROW.size, rms.STATS_BYTES, rms.CODE_BYTES, rms.META_BYTES


def partial_spans(fields):
    rms.require(not fields, "RMS partial ABI has no scalar arguments")
    return spans((1, 2048))[:3]


def encode_spans(fields):
    rms.require(len(fields) == 1 and type(fields[0]) is int and fields[0] in SHIFTS, "qualified RMS encode partition")
    return spans((1, 2048))


PARTIAL = Kernel(Signature("hpc_rms_peak_partial", ("f32", "f32", "u32"), ("x", "gamma", "stats")),
                 "k2rt_hpc_rms_peak_partial", (BUFFER,) * 3, 4, 16, CAPS, partial_spans)
ENCODE = Kernel(Signature("hpc_rms_peak_encode", ("f32", "f32", "u32", "i8", "i32"),
                          ("x", "gamma", "stats", "stream16-codes", "stream16-metadata")),
                "k2rt_hpc_rms_peak_encode", (BUFFER,) * 5 + (U32,), 4, 16, CAPS, encode_spans)


def lower(pd, x, gamma, scratch, codes, metadata, shape, capacities, *, shift=5):
    rms.require(type(pd) is int and pd in (0, 1), "qualified RMS owner")
    views = (x, gamma, scratch, codes, metadata)
    rms.require(all(isinstance(view, View) for view in views) and tuple(view.size for view in views) == spans(shape),
                "exact RMS view sizes")
    rms.require(not any(overlaps(a, b) for a, b in combinations(views, 2)), "RMS graph requires disjoint storage")
    chain = (Launch(pd, PARTIAL, views[:3]), Launch(pd, ENCODE, (*views, shift)))
    for launch in chain:
        check_launch(launch, launch.kernel, capacities)
    return chain


def slice_status(x, gamma):
    rms.require(len(x) == len(gamma) == rms.ROW.size, "RMS raw FP32 row extent")
    _, packed, _, path, _ = references(x, gamma)
    return tuple((label, *unpack_from("<iI", packed.metadata, index * 64)) for index, label in enumerate(path))


def catalog(directory):
    result = {}
    for name, kernel in (("partial", PARTIAL), ("encode", ENCODE)):
        raw = (directory / f"{name}.bin").read_bytes()
        expected = IMAGE_PINS[name]
        rms.require(rms.digest(raw) == expected, f"unqualified RMS {name} image")
        result[kernel.symbol] = dict(pc=0, sha256=expected, payload_bytes=len(raw)), raw
    return result


def engines():
    return {PARTIAL.symbol: "cl", ENCODE.symbol: "cl"}
