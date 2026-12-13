# SPDX-License-Identifier: Apache-2.0
"""Lower the original M1/M4 pack contract to partitioned scalar or SIMD kernels."""

from itertools import combinations

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, check_launch, overlaps

from .contract import digest, require, spans


SHIFTS = {
    (1, 64): (3, 5), (1, 128): (3, 3), (1, 192): (3, 3),
    (4, 64): (2, 3), (4, 128): (2, 2), (4, 192): (1, 1),
}
IMAGE_PINS = {
    "peak": "8d40d0f1a57fed28a53000444b5fb515bd72f90ee29eaad9ef000434c3209722",
    "scalar": "34c14b7426800266892b69f465d20324a7a6e4b4c0037a877a9c7f4c0ecaf5ae",
    "simd": "df0bab15ac9d7902e36f3ae03affc559c9ff8e90e8f914cbe82ad51d09853b3b",
}


def shape_params(shape):
    require(len(shape) == 2 and all(type(x) is int for x in shape) and tuple(shape) in SHIFTS,
            "unreviewed exact pack shape")
    return (*shape, *SHIFTS[tuple(shape)])


def scratch_bytes(shape):
    return spans(shape_params(shape))[1]


def peak_spans(scalars):
    m, groups, peak = scalars
    params = shape_params((m, groups))
    require(peak == params[2], "unreviewed peak partition")
    return spans(params)[:2]


def encode_spans(scalars):
    require(tuple(scalars) == shape_params(scalars[:2]), "unreviewed encoding partition")
    return spans(tuple(scalars))


CAPS = frozenset({"kl1.cl4.core16"})
PEAK = Kernel(Signature("hpc_simd_peak", ("f32", "u32"), ("row-slice", "partial-peaks")),
              "k2rt_hpc_simd_peak", (BUFFER,) * 2 + (U32,) * 3, 4, 16, CAPS, peak_spans)
ENCODE = {name: Kernel(Signature(symbol, ("f32", "u32", "a8", "i32"),
                                 ("row-slice", "partial-peaks", "codes", "metadata")),
                       symbol, (BUFFER,) * 4 + (U32,) * 4, 4, 16, CAPS, encode_spans)
          for name, symbol in (("scalar", "k2rt_hpc_simd_scalar"), ("simd", "k2rt_hpc_simd_pack"))}


def lower_pack(pd, source, scratch, codes, metadata, shape, capacities, *, variant):
    require(variant in ENCODE, "unknown exact pack variant")
    params = shape_params(shape)
    require(not any(overlaps(a, b) for a, b in combinations((source, scratch, codes, metadata), 2)),
            "partitioned pack requires disjoint storage")
    chain = (Launch(pd, PEAK, (source, scratch, *params[:3])),
             Launch(pd, ENCODE[variant], (source, scratch, codes, metadata, *params)))
    for launch in chain:
        check_launch(launch, launch.kernel, capacities)
    return chain


def engines(variant):
    require(variant in ENCODE, "unknown exact pack variant")
    return {PEAK.symbol: "cl", ENCODE[variant].symbol: "cl"}


def catalog(directory, variant):
    require(variant in ENCODE, "unknown exact pack variant")
    result = {}
    for name, kernel in (("peak", PEAK), (variant, ENCODE[variant])):
        data = (directory / f"{name}.bin").read_bytes()
        require(digest(data) == IMAGE_PINS[name], f"unexpected {name} KL1 executable")
        result[kernel.symbol] = dict(pc=0, sha256=IMAGE_PINS[name], payload_bytes=len(data)), data
    return result
