# SPDX-License-Identifier: Apache-2.0
"""Calibrated M28 native pack, SDNN projection and ordered CL finish."""

from hashlib import sha256
from itertools import combinations

from compiler.v04.commands import overlaps
from . import contract, pack28

CONTIGUOUS = frozenset((28, n, g, n) for n, g in ((512, 64), (2048, 64), (6144, 64), (2048, 192)))
SHAPES = CONTIGUOUS | {(28, 2048, 192, 2176)}
STAGES = {
    "pack": (pack28.PACK, "cl", "976628c9ddb10df86ed1a4fb22de0558f282c189534dcebc28fe9b3f5aadd377"),
    "product": (contract.PRODUCT, "sdnn", "d348646847382233c525ea7c1a0f63dd14bb50e9ba15116a712f779bc221c790"),
    "finish": (contract.FINISH, "cl", "4a7fd865f842ecc433623c6a2333896a58b957d27510667fc56668dcebea9002"),
}


def spans(shape):
    if any(type(v) is not int for v in shape) or tuple(shape) not in SHAPES:
        raise ValueError("requires one of the calibrated M28 projection tuples")
    m, n, groups, _ = shape
    x, a, meta = pack28.pack_spans((groups,))
    _, w, s, partial = contract.product_spans((m, n, groups))
    _, _, y = contract.finish_spans(shape)
    return x, a, meta, w, s, partial, y


def lower(pd, x, a, meta, w, s, partial, y, shape, capacities):
    """Return three ordered launches. Add one terminal Wait in the caller."""
    spans(shape)
    if any(overlaps(first, second) for first, second in combinations((x, a, meta, w, s, partial, y), 2)):
        raise ValueError("overlapping dense projection views")
    pack = pack28.lower(pd, x, a, meta, shape[2], capacities)
    return (pack, *contract.lower(pd, a, w, s, meta, partial, y, shape, capacities))


def engines():
    return {kernel.symbol: engine for kernel, engine, _ in STAGES.values()}


def catalog(directory):
    images = {}
    for key, (kernel, _, digest) in STAGES.items():
        blob = (directory / (key + ".bin")).read_bytes()
        if sha256(blob).hexdigest() != digest:
            raise ValueError("unreviewed M28 " + key)
        images[kernel.symbol] = dict(pc=0, sha256=digest, payload_bytes=len(blob)), blob
    return images
