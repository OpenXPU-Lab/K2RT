# SPDX-License-Identifier: Apache-2.0
"""Use a grouped product with an existing canonical Stream16 encoding."""

from dataclasses import replace

from tensor.kl1_hpc_m1_grouped.contract import (
    HEAD_PREFIX, HEAD_SHAPE, HEAD_TAIL, MATRIX_SHAPES, PRODUCT, W8, catalog,
)

from . import stream16
from .commands import Launch, check_launch, overlaps


def supports(n, k, *, output_head=False):
    if type(n) is not int or type(k) is not int or type(output_head) is not bool or k % stream16.GROUP:
        return False
    shape = n, k // stream16.GROUP, W8, 0
    return shape == HEAD_SHAPE if output_head else shape in MATRIX_SHAPES


def product_launches(launch, capacities, *, output_head=False):
    """Replace only the product. Encoding, its metadata and wait remain caller-owned."""
    if not isinstance(launch, Launch) or launch.kernel != stream16.PRODUCT or type(output_head) is not bool:
        raise ValueError("grouped M1 requires a Stream16 product")
    check_launch(launch, stream16.PRODUCT, capacities)
    activation, weights, scales, metadata, output, *shape = launch.arguments
    n, groups, mode, shift = shape
    if mode != W8 or shift != 0 or not supports(n, groups * stream16.GROUP, output_head=output_head):
        raise ValueError("unreviewed grouped M1 matrix or output shard")
    views = activation, weights, scales, metadata, output
    if any(a.size != size for a, size in zip(views, stream16.product_spans(shape), strict=True)):
        raise ValueError("grouped M1 requires exact canonical extents")
    if any(overlaps(a, b) for i, a in enumerate(views) for b in views[i+1:]):
        raise ValueError("grouped M1 requires disjoint views")
    if output_head:
        def split(view, bytes_per_column):
            left = HEAD_PREFIX * bytes_per_column
            return (replace(view, size=left),
                    replace(view, offset=view.offset + left, size=HEAD_TAIL * bytes_per_column))

        w = split(weights, groups * stream16.GROUP)
        s = split(scales, groups * 2)
        y = split(output, 4)
        commands = (
            Launch(launch.owner, PRODUCT, (activation, w[0], s[0], metadata, y[0], HEAD_PREFIX, groups, mode, shift)),
            Launch(launch.owner, stream16.PRODUCT,
                   (activation, w[1], s[1], metadata, y[1], HEAD_TAIL, groups, mode, shift)),
        )
    else:
        commands = (replace(launch, kernel=PRODUCT),)
    for command in commands:
        check_launch(command, command.kernel, capacities)
    return commands


def engines():
    return {PRODUCT.symbol: "sdnn"}
