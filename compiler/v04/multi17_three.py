# SPDX-License-Identifier: Apache-2.0
"""Two-token W8 projection with three positional signed INT8 digits per token."""

from hashlib import sha256
from math import ldexp
from struct import pack, unpack

from . import multi17
from .commands import BUFFER, U32, Kernel, Launch, Signature, check_launch, overlaps
from .packed_residual15 import planar


IMAGE_PINS = dict(pack="aa18ca9dd79da3501429d3ba62dd44055b6fe599b4da398cd47a89c5ad22481c",
                  product="7fdc3a5f299ac8b815750cdeaebffef8519fe6ee0ac205990dea2781f2fe8ca0")


def pack_spans(args):
    tokens, groups = args
    if type(tokens) is not int or tokens != 2:
        raise ValueError("three-digit projection requires two tokens")
    source, compact, metadata = multi17.pack_spans((tokens, groups))
    return source, compact + (groups - 1) * 128, metadata


def product_spans(args):
    tokens, _, groups, _ = args
    _, codes, _ = pack_spans((tokens, groups))
    return codes, *multi17.product_spans(args)[1:]


PACK = Kernel(Signature("multi17_three_pack", ("f32", "a8", "i32"), ("token-k", "k32-three-digit-token")),
              "k2rt_multi17_three_pack", (BUFFER,) * 3 + (U32,) * 2, 4, 16,
              frozenset({"kl1.cl4.core16"}), pack_spans)
PRODUCT = Kernel(Signature("multi17_three_product", ("a8", "w8", "f16", "i32", "f32"), ("n32-k32", "token-pitch")),
                 "k2rt_multi17_three_product", (BUFFER,) * 5 + (U32,) * 4, 4, 8,
                 frozenset({"kl1.sdnn"}), product_spans)


def lower_multi(pd, source, codes, metadata, weights, scales, output, shape, capacities):
    tokens, _, groups, _ = shape
    views = (source, codes, metadata, weights, scales, output)
    if any(overlaps(a, b) for i, a in enumerate(views) for b in views[i + 1:]):
        raise ValueError("three-digit operand alias")
    enc = Launch(pd, PACK, (source, codes, metadata, tokens, groups))
    mul = Launch(pd, PRODUCT, (codes, weights, scales, metadata, output, *shape))
    for op in (enc, mul):
        check_launch(op, op.kernel, capacities)
    return enc, mul


def positional(values):
    hi, lo, exponent = planar(values)
    third = tuple(round(ldexp(value, 14 - exponent)) - ((h * 128 + l) * 128)
                  for value, h, l in zip(values, hi, lo, strict=True))
    return (hi, lo, third), exponent


def packed_reference(raw, tokens, groups):
    extent, code_bytes, metadata = pack_spans((tokens, groups))
    if len(raw) != extent:
        raise ValueError("three-digit FP32 activation extent")
    codes, records = bytearray(code_bytes), bytearray(metadata)
    values = unpack(f"<{extent // 4}f", raw)
    slices = groups // 32
    for token in range(tokens):
        for stripe in range(slices):
            index = token * slices + stripe
            try:
                digits, exponent = positional(values[index * 1024:(index + 1) * 1024])
            except ValueError:
                records[index * 64:index * 64 + 8] = pack("<iI", 0, 1)
                continue
            records[index * 64:index * 64 + 4] = pack("<i", exponent)
            for group in range(32):
                begin = ((stripe * 32 + group) * 8 + token * 4) * 32
                block = (digit[group * 32:group * 32 + 32] for digit in digits)
                codes[begin:begin + 96] = b"".join(pack("<32b", *words) for words in block)
    return bytes(codes), bytes(records)


def engines():
    return {PACK.symbol: "cl", PRODUCT.symbol: "sdnn"}


def catalog(directory):
    images = {}
    for name, kernel in (("pack", PACK), ("product", PRODUCT)):
        blob = (directory / f"{name}.bin").read_bytes()
        pin = IMAGE_PINS[name]
        if sha256(blob).hexdigest() != pin:
            raise ValueError("unexpected three-digit multi17 image " + name)
        images[kernel.symbol] = dict(pc=0, sha256=pin, payload_bytes=len(blob)), blob
    return images
