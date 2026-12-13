# SPDX-License-Identifier: Apache-2.0
"""One-row W8 projection using two signed digits and the original Stream16 product."""

from hashlib import sha256

from compiler.v04 import stream16
from . import contract as exact

PACK = exact.PACK
PRODUCT = stream16.PRODUCT
PACK_LOG2 = {64: 5, 128: 3, 192: 3}
SHAPES = frozenset(((2048, 64, 16, 0), (2048, 192, 16, 0), (2432, 128, 16, 0)))
IMAGE_PINS = {"pack": "f83abea1ad194fc010f0b7c1ecc2c29a7252c67e9fbf9c64ed078c16c6b0ed97",
              "product": "f5f3bf1adbc71b5a6c0b8dab7ab6346f9641708f7520e7a23046058259ab7eb1"}


def pack_spans(args):
    g, = args
    if g not in PACK_LOG2:
        raise ValueError("unreviewed single-row activation length")
    return exact.pack_spans((1, g, PACK_LOG2[g]))


def product_spans(args):
    if any(type(a) is not int for a in args) or tuple(args) not in SHAPES:
        raise ValueError("unreviewed single-row width, group count or format")
    return stream16.product_spans(args)


def lower_stream(pd, source, codes, metadata, weights, scales, output, shape, capacities):
    product_spans(shape)
    _, product = stream16.lower_stream(pd, source, codes, metadata, weights, scales, output, shape, capacities)
    g = shape[1]
    return exact.lower(pd, source, codes, metadata, (1, g, PACK_LOG2[g]), capacities), product


def packed_reference(raw, g):
    pack_spans((g,))
    return exact.packed_reference(raw, 1, g)


def engines():
    return {PACK.symbol: "cl", PRODUCT.symbol: "sdnn"}


def catalog(directory):
    result = {}
    for k, kernel in (("pack", PACK), ("product", PRODUCT)):
        data = (directory / (k + ".bin")).read_bytes()
        if sha256(data).hexdigest() != IMAGE_PINS[k]:
            raise ValueError("unreviewed single-row " + k)
        result[kernel.symbol] = dict(pc=0, sha256=IMAGE_PINS[k], payload_bytes=len(data)), data
    return result
