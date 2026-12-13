# SPDX-License-Identifier: Apache-2.0
"""Native multi-token W8 projections over the Stream16 weight layout."""

from hashlib import sha256
from struct import pack, unpack

from .commands import BUFFER, U32, Kernel, Launch, Signature, check_launch, overlaps
from .packed_residual15 import planar
from .stream16 import GROUP, MAX_GROUPS, N_ALIGN, SLICE_GROUPS


MAX_N, MAX_PITCH = 6144, 65536
TOKENS = (2, 4)
IMAGE_PINS = dict(pack="8eef9193bab5fbbd062c4f74ba72542109d29700d86d63a95034a2253e5f71b5",
                  product="0df0de9fee0625ff93470efa5356028b4aac88c56f63da011519614c5c13fc68")


def pack_spans(args):
    tokens, groups = args
    if type(tokens) is not int or tokens not in TOKENS or type(groups) is not int or not (
            SLICE_GROUPS <= groups <= MAX_GROUPS and groups % SLICE_GROUPS == 0):
        raise ValueError("multi17 requires two or four tokens and whole K1024 slices")
    return tokens * groups * GROUP * 4, ((groups - 1) * (2 * tokens) + 32) * 32, tokens * (groups // SLICE_GROUPS) * 64


def product_spans(args):
    tokens, n, groups, pitch = args
    _, codes, metadata = pack_spans((tokens, groups))
    if type(n) is not int or type(pitch) is not int or not N_ALIGN <= n <= MAX_N or not (
            n <= pitch <= MAX_PITCH and n % N_ALIGN == pitch % N_ALIGN == 0):
        raise ValueError("multi17 requires N128 and an aligned covering output pitch")
    return codes, n * groups * GROUP, n * groups * 2, metadata, ((tokens - 1) * pitch + n) * 4


PACK = Kernel(Signature("multi17_pack", ("f32", "a8", "i32"), ("token-k", "k32-paired-token")),
              "k2rt_multi17_pack", (BUFFER,) * 3 + (U32,) * 2, 4, 16,
              frozenset({"kl1.cl4.core16"}), pack_spans)
PRODUCT = Kernel(Signature("multi17_product", ("a8", "w8", "f16", "i32", "f32"), ("n32-k32", "token-pitch")),
                 "k2rt_multi17_product", (BUFFER,) * 5 + (U32,) * 4, 4, 8,
                 frozenset({"kl1.sdnn"}), product_spans)


def lower_multi(pd, source, codes, metadata, weights, scales, output, shape, capacities):
    tokens, _, groups, _ = shape
    views = (source, codes, metadata, weights, scales, output)
    if any(overlaps(a, b) for i, a in enumerate(views) for b in views[i + 1:]):
        raise ValueError("multi17 operand alias")
    enc = Launch(pd, PACK, (source, codes, metadata, tokens, groups))
    mul = Launch(pd, PRODUCT, (codes, weights, scales, metadata, output, *shape))
    for op in (enc, mul):
        check_launch(op, op.kernel, capacities)
    return enc, mul


def packed_reference(raw, tokens, groups):
    span, compact, meta = pack_spans((tokens, groups))
    if len(raw) != span:
        raise ValueError("multi17 activation input extent")
    data, records = bytearray(compact), bytearray(meta)
    values = unpack(f"<{span // 4}f", raw)
    depth = SLICE_GROUPS * GROUP
    slices = groups // SLICE_GROUPS
    for token in range(tokens):
        for stripe in range(slices):
            index = token * slices + stripe
            block = values[index * depth:(index + 1) * depth]
            try:
                hi, lo, exponent = planar(block)
            except ValueError:
                records[index * 64:index * 64 + 8] = pack("<iI", 0, 1)
                continue
            records[index * 64:index * 64 + 4] = pack("<i", exponent)
            for group in range(SLICE_GROUPS):
                start = ((stripe * SLICE_GROUPS + group) * (2 * tokens) + token * 2) * GROUP
                pos = group * GROUP
                data[start:start + 64] = pack("<64b", *hi[pos:pos + GROUP], *lo[pos:pos + GROUP])
    return bytes(data), bytes(records)


def engines():
    return {PACK.symbol: "cl", PRODUCT.symbol: "sdnn"}


def catalog(directory):
    images = {}
    for name, kernel in (("pack", PACK), ("product", PRODUCT)):
        raw = (directory / f"{name}.bin").read_bytes()
        identity = IMAGE_PINS[name]
        if sha256(raw).hexdigest() != identity:
            raise ValueError("unexpected multi17 image " + name)
        images[kernel.symbol] = dict(pc=0, sha256=identity, payload_bytes=len(raw)), raw
    return images
