# SPDX-License-Identifier: Apache-2.0
"""Lower the compact M28 projection from resident FP32 activation."""

from dataclasses import replace
from itertools import combinations

from compiler.v04.commands import Launch, check_launch, overlaps
from tensor.kl1_hpc_dense import pack28, scaleadd

from . import contract


PRODUCT = replace(contract.PRODUCT, symbol="k2rt_hpc_dense_compact_scaleadd_product",
                  signature=replace(contract.PRODUCT.signature, operation="hpc_dense_compact_scaleadd_product"))


def pack_spans(args):
    groups, = args
    x, activation, metadata = pack28.pack_spans(args)
    return x, activation + contract.check_geometry(contract.LIVE, groups) * contract.FACTOR_BYTES, metadata


PACK = replace(pack28.PACK, symbol="k2rt_hpc_dense_compact_pack",
               signature=replace(pack28.PACK.signature, operation="hpc_dense_compact_pack",
                                 layout=("token-k", "k32-row128-plus-factors", "token-k1024")),
               pointer_spans=pack_spans)


def spans(shape):
    x, _, metadata, weights, scales, _, output = scaleadd.spans(shape)
    _, activation, _ = pack_spans((shape[2],))
    partial, _, _ = contract.finish_spans(shape)
    return x, activation, metadata, weights, scales, partial, output


def lower(pd, x, a, meta, w, s, partial, y, shape, capacities):
    views = x, a, meta, w, s, partial, y
    if type(pd) is not int or pd not in (0, 1):
        raise ValueError("KL1 domain")
    for v, extent in zip(views, spans(shape), strict=True):
        if (any(type(value) is not int for value in (v.owner, v.allocation, v.offset, v.size))
                or type(capacities.get((pd, v.allocation))) is not int or v.size != extent):
            raise ValueError("expected exact integer KL1 views and capacities")
    if any(overlaps(a, b) for a, b in combinations(views, 2)):
        raise ValueError("overlapping compact projection views")
    launches = (
        Launch(pd, PACK, (x, a, meta, shape[2])),
        Launch(pd, PRODUCT, (a, w, s, partial, *shape[:3])),
        Launch(pd, contract.FINISH, (partial, meta, y, *shape)),
    )
    for launch in launches:
        check_launch(launch, launch.kernel, capacities)
    return launches
