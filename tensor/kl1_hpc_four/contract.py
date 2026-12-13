# SPDX-License-Identifier: Apache-2.0
"""Four-token, three-digit projection over the resident Stream16 W8 planes."""

from hashlib import sha256
from math import ldexp
from struct import pack, unpack

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, check_launch, overlaps
from compiler.v04.packed_residual15 import planar
from compiler.v04.stream16 import GROUP, MAX_GROUPS, N_ALIGN, SLICE_GROUPS


TOKENS = 4
DIGITS = 3
ROWS_PER_TOKEN = 4
PHYSICAL_ROWS = TOKENS * ROWS_PER_TOKEN
MAX_N = 6144
MAX_PITCH = 65536
RECORD_BYTES = 64
SLICE_K = GROUP * SLICE_GROUPS

IMAGE_PINS = {
    "pack": "ec7542614f05e884f126f6dc0df881da89e9ff3635bdda6de804e8e0b8f11113",
    "product": "72e1841ce9d1d421c817a3472a9d844ca435c3f90332c9e8d7bd52f592613eca",
}


def pack_spans(args):
    tokens, groups = args
    if (type(tokens) is not int or tokens != TOKENS or type(groups) is not int
            or not SLICE_GROUPS <= groups <= MAX_GROUPS or groups % SLICE_GROUPS):
        raise ValueError("four-token projection requires whole K1024 slices, K at most 6144")
    return (tokens * groups * GROUP * 4,
            ((groups - 1) * PHYSICAL_ROWS + 32) * GROUP,
            tokens * (groups // SLICE_GROUPS) * RECORD_BYTES)


def product_spans(args):
    tokens, n, groups, pitch = args
    _, codes, metadata = pack_spans((tokens, groups))
    if (type(n) is not int or type(pitch) is not int or not N_ALIGN <= n <= MAX_N
            or not n <= pitch <= MAX_PITCH or n % N_ALIGN or pitch % N_ALIGN):
        raise ValueError("four-token output width and pitch require N128 alignment and admitted ranges")
    return codes, n * groups * GROUP, n * groups * 2, metadata, ((tokens - 1) * pitch + n) * 4


PACK = Kernel(Signature("hpc_four_pack", ("f32", "a8", "i32"), ("token-k", "k32-three-digit-token")),
              "k2rt_multi17_four_pack", (BUFFER,) * 3 + (U32,) * 2, 4, 16,
              frozenset({"kl1.cl4.core16"}), pack_spans)
PRODUCT = Kernel(Signature("hpc_four_product", ("a8", "w8", "f16", "i32", "f32"),
                           ("n32-k32", "token-pitch")),
                 "k2rt_multi17_four_product", (BUFFER,) * 5 + (U32,) * 4, 4, 8,
                 frozenset({"kl1.sdnn"}), product_spans)


def lower_multi(pd, source, codes, metadata, weights, scales, output, shape, capacities):
    tokens, _, groups, _ = shape
    views = (source, codes, metadata, weights, scales, output)
    if any(overlaps(a, b) for i, a in enumerate(views) for b in views[i + 1:]):
        raise ValueError("four-token operands overlap")
    encode = Launch(pd, PACK, (source, codes, metadata, tokens, groups))
    product = Launch(pd, PRODUCT, (codes, weights, scales, metadata, output, *shape))
    for launch in (encode, product):
        check_launch(launch, launch.kernel, capacities)
    return encode, product


def positional(values):
    hi, lo, exponent = planar(values)
    third = tuple(round(ldexp(value, 14 - exponent)) - (h * 128 + l) * 128
                  for value, h, l in zip(values, hi, lo, strict=True))
    return (hi, lo, third), exponent


def packed_reference(raw, tokens, groups):
    extent, codes_size, metadata_size = pack_spans((tokens, groups))
    if len(raw) != extent:
        raise ValueError("four-token FP32 activation extent")
    codes, records = bytearray(codes_size), bytearray(metadata_size)
    values = unpack(f"<{extent // 4}f", raw)
    slices = groups // SLICE_GROUPS
    for token in range(tokens):
        for stripe in range(slices):
            index = token * slices + stripe
            start = index * SLICE_K
            record = index * RECORD_BYTES
            try:
                digits, exponent = positional(values[start:start + SLICE_K])
            except ValueError:
                records[record:record + 8] = pack("<iI", 0, 1)
                continue
            records[record:record + 4] = pack("<i", exponent)
            for group in range(SLICE_GROUPS):
                begin = ((stripe * SLICE_GROUPS + group) * PHYSICAL_ROWS + token * ROWS_PER_TOKEN) * GROUP
                block = (digit[group * GROUP:(group + 1) * GROUP] for digit in digits)
                codes[begin:begin + DIGITS * GROUP] = b"".join(pack("<32b", *words) for words in block)
    return bytes(codes), bytes(records)


def engines():
    return {PACK.symbol: "cl", PRODUCT.symbol: "sdnn"}


def catalog(directory):
    images = {}
    for name, kernel in (("pack", PACK), ("product", PRODUCT)):
        image = (directory / f"{name}.bin").read_bytes()
        identity = IMAGE_PINS[name]
        if sha256(image).hexdigest() != identity:
            raise ValueError("unexpected four-token image " + name)
        images[kernel.symbol] = dict(pc=0, sha256=identity, payload_bytes=len(image)), image
    return images
