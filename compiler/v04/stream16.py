# SPDX-License-Identifier: Apache-2.0
"""Bind one long-K paired projection to the new resident SDNN stream."""

from dataclasses import dataclass
from hashlib import sha256
from struct import pack, unpack

from tensor.kl1_flow9.contract import MODE_BITS, N_ALIGN

from .commands import BUFFER, U32, Kernel, Launch, Signature, View, check_launch, overlaps
from .packed_graph import GUARD
from .packed_math import prepare_weights
from .packed_residual15 import WEIGHT_MODES, planar
from .paired_tiles15 import DEPTH, Projection, Status, depth_chunks, weight_chunks


GROUP = 32
SLICE_GROUPS = DEPTH // GROUP
MAX_GROUPS = 192
MAX_N = 65536
IMAGE_PINS = dict(pack="ab449b62ad617ba55774ae3ca2431c134b2b0fd7a3488b0371cdeb3c9ba661ce",
                  product="f5f3bf1adbc71b5a6c0b8dab7ab6346f9641708f7520e7a23046058259ab7eb1")


def pack_spans(args):
    groups, = args
    if not SLICE_GROUPS <= groups <= MAX_GROUPS or groups % SLICE_GROUPS:
        raise ValueError("stream16 requires whole K1024 slices and K at most 6144")
    return groups * GROUP * 4, ((groups - 1) * 4 + 32) * 32, (groups // SLICE_GROUPS) * 64


def product_spans(args):
    n, groups, mode, post_shift = args
    _, codes, meta = pack_spans((groups,))
    if not N_ALIGN <= n <= MAX_N or n % N_ALIGN or mode not in WEIGHT_MODES or not 0 <= post_shift <= 16:
        raise ValueError("stream16 output, mode or output scale")
    return codes, n * groups * GROUP * MODE_BITS[mode][1] // 8, n * groups * 2, meta, n * 4


PACK = Kernel(Signature("stream16_pack", ("f32", "a8", "i32"), ("row", "k32x4")),
              "k2rt_stream16_pack", (BUFFER,) * 3 + (U32,), 4, 16,
              frozenset({"kl1.cl4.core16"}), pack_spans)
PRODUCT = Kernel(Signature("stream16_product", ("a8", "w4-w8", "f16", "i32", "f32"), ("n32-k32",)),
                 "k2rt_stream16_product", (BUFFER,) * 5 + (U32,) * 4, 4, 8,
                 frozenset({"kl1.sdnn"}), product_spans)


@dataclass(frozen=True)
class WeightPlanes:
    logical_n: int
    physical_n: int
    mode: int
    groups: int
    codes: bytes
    scales: bytes


def prepare_stream_weights(raw, n, k, mode):
    """Join the existing N32-major 1024-depth panels along their K32 dimension."""
    if type(n) is not int or type(k) is not int or not 1 <= n <= MAX_N or mode not in WEIGHT_MODES or k % GROUP:
        raise ValueError("stream16 GGML matrix shape or type")
    groups = k // GROUP
    pack_spans((groups,))
    _, width = MODE_BITS[mode]
    stride_w, stride_s = SLICE_GROUPS * GROUP * (GROUP * width // 8), SLICE_GROUPS * GROUP * 2
    slices = tuple(prepare_weights(chunk, n, DEPTH, mode).shards for chunk in weight_chunks(raw, n, k, mode))
    codes, scales = [], []
    for stripes in zip(*slices, strict=True):
        first = stripes[0]
        tiles = first.kernel_n // GROUP
        if any((shard.n, shard.kernel_n, shard.column_start) != (first.n, first.kernel_n, first.column_start)
               for shard in stripes):
            raise ValueError("stream16 inconsistent N32 topology")
        for tile in range(tiles):
            codes.extend(s.w[tile * stride_w:(tile + 1) * stride_w] for s in stripes)
            scales.extend(s.scales[tile * stride_s:(tile + 1) * stride_s] for s in stripes)
    physical = (n + N_ALIGN - 1) // N_ALIGN * N_ALIGN
    result = WeightPlanes(n, physical, mode, groups, b"".join(codes), b"".join(scales))
    _, weight_bytes, scale_bytes, _, _ = product_spans((physical, groups, mode, 0))
    if (len(result.codes), len(result.scales)) != (weight_bytes, scale_bytes):
        raise ValueError("stream16 interleaved weight extents")
    return result


def packed_reference(raw, groups):
    source, codes, meta = pack_spans((groups,))
    if len(raw) != source:
        raise ValueError("stream16 FP32 source extent")
    result = bytearray(codes)
    records = bytearray(meta)
    count = groups // SLICE_GROUPS
    for slice in range(count):
        values = unpack(f"<{DEPTH}f", raw[slice * DEPTH * 4:(slice + 1) * DEPTH * 4])
        hi, lo, exponent = planar(values)
        records[slice * 64:slice * 64 + 4] = pack("<i", exponent)
        for group in range(SLICE_GROUPS):
            start = (slice * SLICE_GROUPS + group) * 128
            pos = group * GROUP
            result[start:start + 64] = pack("<64b", *hi[pos:pos + GROUP], *lo[pos:pos + GROUP])
    return bytes(result), bytes(records)


def lower_stream(pd, source, codes, metadata, weights, scales, output, shape, capacities):
    n, groups, mode, shift = shape
    views = (source, codes, metadata, weights, scales, output)
    if any(overlaps(a, b) for i, a in enumerate(views) for b in views[i + 1:]):
        raise ValueError("stream16 operand alias")
    pack_op = Launch(pd, PACK, (source, codes, metadata, groups))
    product_op = Launch(pd, PRODUCT, (codes, weights, scales, metadata, output, n, groups, mode, shift))
    for op in (pack_op, product_op):
        check_launch(op, op.kernel, capacities)
    return pack_op, product_op


def engines():
    return {PACK.symbol: "cl", PRODUCT.symbol: "sdnn"}


def catalog(directory):
    images = {}
    for label, kernel in (("pack", PACK), ("product", PRODUCT)):
        data = (directory / (label + ".bin")).read_bytes()
        identity = IMAGE_PINS[label]
        if sha256(data).hexdigest() != identity:
            raise ValueError("unexpected stream16 kernel " + label)
        images[kernel.symbol] = dict(pc=0, sha256=identity, payload_bytes=len(data)), data
    return images


def model_projection(k, n, raw):
    """Use the paired graph's guarded template ABI, optionally without reading model weights."""
    groups = k // GROUP
    shape = n, groups, 16, 0
    src_bytes, _, _ = pack_spans((groups,))
    code_bytes, weight_bytes, scale_bytes, meta_bytes, output_bytes = product_spans(shape)
    if src_bytes != k * 4:
        raise ValueError("stream16 source depth is not K32 aligned")
    source = View(0, 0, 0, src_bytes)
    initial, guards, cursor = bytearray(), [], 0

    def reserve(length, data=None):
        nonlocal cursor
        start = cursor + len(GUARD)
        end = start + length
        guards.extend(((View(0, 1, cursor, len(GUARD)), GUARD), (View(0, 1, end, len(GUARD)), GUARD)))
        if raw is not None:
            initial.extend(GUARD)
            initial.extend(data if data is not None else b"\xa5" * length)
            initial.extend(GUARD)
        cursor = end + len(GUARD)
        return View(0, 1, start, length)

    weights = None if raw is None else prepare_stream_weights(raw, n, k, 16)
    x = reserve(code_bytes)
    meta = reserve(meta_bytes)
    w = reserve(weight_bytes, None if weights is None else weights.codes)
    s = reserve(scale_bytes, None if weights is None else weights.scales)
    y = reserve(output_bytes)
    arena = View(0, 1, 0, cursor)
    launches = lower_stream(0, source, x, meta, w, s, y, shape, {(0, 0): source.size, (0, 1): cursor})
    status = Status(meta, tuple(i * 64 + 4 for i in range(groups // SLICE_GROUPS)))
    return Projection(arena, bytes(initial), tuple(guards), (status,), y, n,
                      launches, depth_chunks(k), (n,))
