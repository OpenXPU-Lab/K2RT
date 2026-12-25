# SPDX-License-Identifier: Apache-2.0
"""M28 product and finish with one FP32 row per token and K1024 slice."""

from struct import pack_into, unpack_from

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, check_launch, overlaps
from tensor.kl1_hpc_dense import contract as dense


LIVE, PHYSICAL, FACTOR_BYTES = 28, 128, 8192


def check_geometry(m, groups):
    if type(m) is not int or m != LIVE or type(groups) is not int or groups not in (64, 192):
        raise ValueError("dense compact slices require M28 and K2048/K6144")
    return groups // 32


def product_spans(args):
    m, n, groups = args
    slices = check_geometry(m, groups)
    activation, weights, scales, _ = dense.product_spans(args)
    return activation + slices * FACTOR_BYTES, weights, scales, slices * m * n * 4


def finish_spans(args):
    m, n, groups, _ = args
    _, metadata, output = dense.finish_spans(args)
    return product_spans((m, n, groups))[-1], metadata, output


PRODUCT = Kernel(Signature("hpc_dense_compact_product", ("a8", "w8", "f16", "f32"),
                           ("k32-row128-plus-factors", "n32-k32", "k1024-token-n")),
                 "k2rt_hpc_dense_compact_product", (BUFFER,) * 4 + (U32,) * 3, 4, 8,
                 frozenset({"kl1.sdnn"}), product_spans)
FINISH = Kernel(Signature("hpc_dense_compact_finish", ("f32", "i32", "f32"), ("k1024-token-n", "token-pitch")),
                "k2rt_hpc_dense_compact_finish", (BUFFER,) * 3 + (U32,) * 4, 4, 16,
                frozenset({"kl1.cl4.core16"}), finish_spans)


def lower(pd, activation, weights, scales, metadata, partial, output, shape, capacities):
    views = activation, weights, scales, metadata, partial, output
    if any(overlaps(a, b) for i, a in enumerate(views) for b in views[i+1:]):
        raise ValueError("dense compact slice operands overlap")
    product = Launch(pd, PRODUCT, (activation, weights, scales, partial, *shape[:3]))
    finish = Launch(pd, FINISH, (partial, metadata, output, *shape))
    for op in (product, finish):
        check_launch(op, op.kernel, capacities)
    return product, finish


def append_factors(activation, metadata, groups):
    slices = check_geometry(LIVE, groups)
    _, span, records = dense.pack_spans((LIVE, groups))
    if len(activation) != span or len(metadata) != records or any(activation[-FACTOR_BYTES:]):
        raise ValueError("dense compact input layout or zero-tail contract")
    result = bytearray(activation) + bytearray(slices * FACTOR_BYTES)
    for token in range(LIVE):
        for stripe in range(slices):
            exponent, invalid = unpack_from("<iI", metadata, (token * slices + stripe) * 64)
            if invalid or not -80 <= exponent <= 64:
                continue
            start = span + stripe * FACTOR_BYTES + token * 256
            for digit in range(3):
                bits = (127 + exponent - digit * 7) << 23
                pack_into("<16I", result, start + digit * 64, *([bits] * 16))
    return bytes(result)
