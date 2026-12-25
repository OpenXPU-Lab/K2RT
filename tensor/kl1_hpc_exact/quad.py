# SPDX-License-Identifier: Apache-2.0
"""Three-digit T4 with native rounding. Same views as tensor.kl1_hpc_four."""

from hashlib import sha256

from tensor.kl1_hpc_four import contract as legacy
from . import contract as exact

PACK = exact.PACK
PRODUCT = legacy.PRODUCT
PACK_LOG2 = {64: 3, 128: 2, 192: 1}
SHAPES = frozenset(((4, 512, 64, 512), (4, 2048, 64, 2048), (4, 6144, 64, 6144),
                    (4, 2048, 192, 2048), (4, 2048, 192, 2176), (4, 2432, 128, 2688)))
IMAGE_PINS = {"pack": "f83abea1ad194fc010f0b7c1ecc2c29a7252c67e9fbf9c64ed078c16c6b0ed97",
              "product": legacy.IMAGE_PINS["product"]}


def pack_spans(args):
    m, g = args
    if m != 4 or g not in PACK_LOG2:
        raise ValueError("unreviewed T4 activation dimensions")
    return exact.pack_spans((m, g, PACK_LOG2[g]))


def product_spans(args):
    if tuple(args) not in SHAPES:
        raise ValueError("unreviewed projection shape or pitch")
    return legacy.product_spans(args)


def lower_multi(pd, source, codes, metadata, weights, scales, output, shape, capacities):
    product_spans(shape)
    # Reuse the original view separation, extents and SDNN scalar checks.
    _, product = legacy.lower_multi(pd, source, codes, metadata, weights, scales, output, shape, capacities)
    m, _, g, _ = shape
    encode = exact.lower(pd, source, codes, metadata, (m, g, PACK_LOG2[g]), capacities)
    return encode, product


def packed_reference(raw, m, g):
    pack_spans((m, g))
    return exact.packed_reference(raw, m, g)


def engines():
    return {PACK.symbol: "cl", PRODUCT.symbol: "sdnn"}


def catalog(directory):
    result = {}
    for k, kernel in (("pack", PACK), ("product", PRODUCT)):
        data = (directory / (k + ".bin")).read_bytes()
        if sha256(data).hexdigest() != IMAGE_PINS[k]:
            raise ValueError("unreviewed T4 " + k)
        result[kernel.symbol] = dict(pc=0, sha256=IMAGE_PINS[k], payload_bytes=len(data)), data
    return result
