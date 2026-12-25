# SPDX-License-Identifier: Apache-2.0
"""Ordered W8 product over resident Stream16 weight and scale planes."""

from dataclasses import replace
from hashlib import sha256

from compiler.v04 import stream16


W8 = 16
HEAD_SHAPE = (65280, 64, W8, 0)
HEAD_TAIL = 256
HEAD_PREFIX = HEAD_SHAPE[0] - HEAD_TAIL
MATRIX_SHAPES = frozenset((n, groups, W8, 0) for n, groups in (
    (512, 64), (2048, 64), (6144, 64), (2048, 192),
))
PRODUCT_SHAPES = MATRIX_SHAPES | {(HEAD_PREFIX, *HEAD_SHAPE[1:])}
IMAGE_PIN = "e9a8ace4b989be6e601c1b86b3cb28fce0f29e24815929a87453ee558ab54b53"
ELF_PIN = "1cc0c1b3dfbc707c61ffa6539a4f5c714d30d2bb99671b9edea00892f1a5eca7"
SOURCE_PIN = "e781f09259f125dae94a5294322f10802965e29aa20d6744009afe97211ce216"


def product_spans(shape):
    if any(type(value) is not int for value in shape) or tuple(shape) not in PRODUCT_SHAPES:
        raise ValueError("unreviewed canonical grouped M1 product shape")
    return stream16.product_spans(shape)


PRODUCT = replace(
    stream16.PRODUCT,
    signature=replace(stream16.PRODUCT.signature, operation="hpc_m1_grouped_gather_product",
                      types=("a8", "w8", "f16", "i32", "f32")),
    symbol="k2rt_hpc_m1_grouped_gather_product",
    pointer_spans=product_spans,
)


def catalog(directory):
    data = (directory / "product.bin").read_bytes()
    if sha256(data).hexdigest() != IMAGE_PIN:
        raise ValueError("unexpected canonical grouped M1 product image")
    return {PRODUCT.symbol: (dict(pc=0, sha256=IMAGE_PIN, payload_bytes=len(data)), data)}
