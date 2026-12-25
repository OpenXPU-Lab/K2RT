# SPDX-License-Identifier: Apache-2.0
"""M28 contiguous projection with two separately rounded EW operands."""
from dataclasses import replace
from hashlib import sha256

from compiler.v04.commands import Launch, check_launch
from . import plan


SHAPES = plan.CONTIGUOUS
REFERENCE = plan.STAGES["product"][0]
PRODUCT = replace(REFERENCE, symbol="k2rt_hpc_dense_scaleadd_product",
                  signature=replace(REFERENCE.signature, operation="hpc_dense_scaleadd_product"))
PRODUCT_PIN = "25ba30990495df1b21a2518b5ecfe085afd8f81c62b460cc96a3413bd9e6eb13"
STAGES = dict(plan.STAGES, product=(PRODUCT, "sdnn", PRODUCT_PIN))


def spans(shape):
    if tuple(shape) not in SHAPES:
        raise ValueError("scale-add requires a contiguous M28 calibration")
    return plan.spans(shape)


def lower(pd, x, a, meta, w, s, partial, y, shape, capacities):
    """Emit the ordered pack, projection and finish. The caller owns synchronization."""
    sizes = spans(shape)
    if type(pd) is not int or pd not in (0, 1):
        raise ValueError("KL1 domain")
    for v, size in zip((x, a, meta, w, s, partial, y), sizes, strict=True):
        if (any(type(t) is not int for t in (v.owner, v.allocation, v.offset, v.size))
                or type(capacities.get((pd, v.allocation))) is not int or v.size != size):
            raise ValueError("expected exact integer KL1 views and capacities")
    pack, base, finish = plan.lower(pd, x, a, meta, w, s, partial, y, shape, capacities)
    product = Launch(pd, PRODUCT, base.arguments)
    check_launch(product, PRODUCT, capacities)
    return pack, product, finish


def engines():
    return {kernel.symbol: engine for kernel, engine, _ in STAGES.values()}


def catalog(directory):
    images = {}
    for name, (kernel, _, pin) in STAGES.items():
        payload = (directory / (name + ".bin")).read_bytes()
        if sha256(payload).hexdigest() != pin:
            raise ValueError("unreviewed scale-add " + name)
        images[kernel.symbol] = dict(pc=0, sha256=pin, payload_bytes=len(payload)), payload
    return images
