# SPDX-License-Identifier: Apache-2.0
"""Lower packed K32 matrix products to the ordered KL1 flow kernel."""

from argparse import ArgumentParser
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import partial
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from struct import Struct, error as StructError

from .commands import BUFFER, U32, Kernel, Operation, Signature, View, overlaps
from tensor.kl1_flow9.contract import (ALIGNMENT, CLUSTERS, CORES, FEATURES, FP32_FEATURES, K_GROUP,
                                    MODE_BITS, N_ALIGN, N_MAX, ORDERED, SYMBOL,
                                    activation_rows, formats, group_count, scale_bytes, spans)


F16, F32 = Struct("<e"), Struct("<f")
SIGNED8 = tuple((value ^ 128) - 128 for value in range(256))
_A4_CODES = bytes(range(8)) + bytes(range(248, 256))
_A4_LOW_NIBBLES = bytes(value & 15 for value in range(256))
_A4_HIGH_NIBBLES = bytes((value & 15) << 4 for value in range(256))
NUMPY_AUTO_BLOCKS = 32768


def _signatures(scale_dtype, x_layout="g32-row32"):
    return {mode: Signature("project_packed_ordered", (f"s{a}", f"s{w}", scale_dtype, "f32"),
                            (x_layout, "n32-g32-k-lane", "n32-g32-lane", "row-major"))
            for mode, (a, w) in MODE_BITS.items()}


SIGNATURES = _signatures("f16")
FP32_SIGNATURES = _signatures("f32")


def _variant_spans(arguments, mode, scale_dtype, layout):
    if arguments[3] != mode:
        raise ValueError("mode differs from the ordered flow kernel signature")
    return spans(arguments, scale_dtype=scale_dtype, layout=layout)


def _kernels(signatures, scale_dtype, layout="padded"):
    features = FEATURES if scale_dtype == "f16" else FP32_FEATURES
    if layout == "compact":
        features = features | {"kl1.flow.compact"}
    return tuple(Kernel(signature, SYMBOL, (BUFFER,) * 4 + (U32,) * 5, CLUSTERS, CORES,
                        features, lambda args, mode=mode: _variant_spans(args, mode, scale_dtype, layout),
                        pointer_alignment=ALIGNMENT)
                 for mode, signature in signatures.items())


KERNELS_F16 = _kernels(SIGNATURES, "f16")
KERNELS_F32 = _kernels(FP32_SIGNATURES, "f32")
COMPACT_SIGNATURES = _signatures("f16", "g32-row4-aligned")
KERNELS_COMPACT = _kernels(COMPACT_SIGNATURES, "f16", "compact")
KERNELS = KERNELS_F16 + KERNELS_F32 + KERNELS_COMPACT


@dataclass(frozen=True)
class ActivationTile:
    row_start: int
    m: int
    x: bytes


@dataclass(frozen=True)
class Activations:
    m: int
    k: int
    bits: int
    activation_scales: tuple[float, ...]
    codes: bytes
    tiles: tuple[ActivationTile, ...]
    layout: str = "padded"


@dataclass(frozen=True)
class WeightShard:
    column_start: int
    n: int
    kernel_n: int
    w: bytes
    scales: bytes


@dataclass(frozen=True)
class Weights:
    n: int
    k: int
    mode: int
    activation_scales: tuple[float, ...]
    shards: tuple[WeightShard, ...]
    scale_dtype: str = "f16"


@dataclass(frozen=True)
class ProjectionTile:
    activation_index: int
    weight_index: int
    row_start: int
    column_start: int
    n: int
    arguments: tuple[int, int, int, int, int]
    scale_dtype: str = "f16"


def _count(value, label):
    if type(value) is not int or not 0 < value < 1 << 32:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _buffer(data, size, label):
    try:
        raw = memoryview(data).cast("B")
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a contiguous byte buffer") from error
    if len(raw) != size:
        raise ValueError(f"{label} has {len(raw)} bytes, expected {size}")
    return raw


def _f32(value):
    return F32.unpack(F32.pack(value))[0]


def _factors(scales, groups):
    values = (scales,) * groups if type(scales) in (int, float) else scales
    if not isinstance(values, Sequence) or len(values) != groups:
        raise ValueError("expected a shared activation scale or one scale per K32 group")
    result = []
    for value in values:
        if type(value) not in (int, float):
            raise ValueError("activation scales must be finite FP32 values")
        try:
            rounded = _f32(value)
        except (OverflowError, ValueError, StructError) as error:
            raise ValueError("activation scale exceeds FP32") from error
        if not isfinite(rounded) or (value != 0 and rounded == 0):
            raise ValueError("non-finite or underflowed FP32 activation scale")
        result.append(rounded)
    return tuple(result)


class ScaleNeedsFP32(ValueError):
    """The exact fold cannot be stored in a binary16 scale plane."""


def _scaled_weight(raw_scale, activation_scale, scale_dtype):
    weight_scale = F16.unpack(raw_scale)[0]
    if not isfinite(weight_scale):
        raise ValueError("non-finite packed weight scale")
    if scale_dtype == "f16" and activation_scale == 1.0:
        return raw_scale
    value = weight_scale * activation_scale
    storage = F16 if scale_dtype == "f16" else F32
    try:
        raw = storage.pack(value)
    except OverflowError as error:
        raise (ScaleNeedsFP32 if scale_dtype == "f16" else ValueError)(f"combined block scale exceeds {scale_dtype.upper()}") from error
    rounded = storage.unpack(raw)[0]
    if not isfinite(rounded):
        raise (ScaleNeedsFP32 if scale_dtype == "f16" else ValueError)(f"combined block scale exceeds {scale_dtype.upper()}")
    if scale_dtype == "f16" and rounded != value:
        raise ScaleNeedsFP32("combined block scale is not exactly representable in FP16")
    return raw


def _same_factors(a, b):
    # Signed zero determines the sign of a zero scaled product.
    return len(a) == len(b) and all(F32.pack(x) == F32.pack(y) for x, y in zip(a, b, strict=True))


def _pack_a4_codes(codes):
    if codes.translate(None, _A4_CODES):
        raise ValueError("A4 activation code outside [-8, 7]")
    low = codes[::2].translate(_A4_LOW_NIBBLES)
    high = codes[1::2].translate(_A4_HIGH_NIBBLES)
    # Every byte's bit fields are disjoint, so one integer OR packs the tile.
    pairs = int.from_bytes(low, "little") | int.from_bytes(high, "little")
    return pairs.to_bytes(len(low), "little")


def pack_activation_codes(codes, m, k, mode, *, activation_scales=1.0, layout="padded"):
    """Snapshot signed row-major codes and pack each activation tile once.

    The source uses one two's-complement byte per code in both A8 and A4.
    A4 source codes must be in [-8, 7]. The logical rows retain their order.
    """
    return _pack_rows(codes, m, k, mode, _factors(activation_scales, group_count(k, mode)), layout)


def _pack_rows(codes, m, k, mode, factors, layout):
    """Internal fast path for a graph with immutable, already validated scales."""
    _count(m, "M")
    groups = group_count(k, mode)
    a_bits, _ = formats(mode)
    source = _buffer(codes, m * k, "activation codes")
    values = codes if type(codes) is bytes else bytes(source)
    # A tile is reused by every N shard and by any compatible weight matrix.
    width = K_GROUP * a_bits // 8
    row_bytes = groups * width
    row_limit = min(K_GROUP, 64 // groups)
    tiles = []
    for start in range(0, m, row_limit):
        count = min(row_limit, m - start)
        pitch = activation_rows(count, layout)
        rows = values[start * k:(start + count) * k]
        if a_bits == 4:
            rows = _pack_a4_codes(rows)
        if groups == 1:
            payload = rows.ljust(K_GROUP * width, b"\0")
        elif count == 1:
            # Interior groups share the same row pitch. The final load still
            # needs a full 32-row window for either activation layout.
            padding = bytes((pitch - 1) * width)
            blocks = [rows[i:i + width] for i in range(0, row_bytes, width)]
            payload = padding.join(blocks) + bytes((K_GROUP - 1) * width)
        else:
            payload = bytearray(((groups - 1) * pitch + K_GROUP) * width)
            for group in range(groups):
                offset = group * pitch * width
                for first in range(group * width, len(rows), row_bytes):
                    payload[offset:offset + width] = rows[first:first + width]
                    offset += width
            payload = bytes(payload)
        tiles.append(ActivationTile(start, count, payload))
    return Activations(m, k, a_bits, factors, values, tuple(tiles), layout)


def prepare_activations(raw, m, k, mode, *, activation_scales=1.0, layout="padded"):
    """Quantize little-endian row-major FP32 using explicit shared K32 scales."""
    _count(m, "M")
    groups = group_count(k, mode)
    a_bits, _ = formats(mode)
    data = _buffer(raw, m * k * 4, "FP32 activations")
    factors = _factors(activation_scales, groups)
    lower, upper = -(1 << (a_bits - 1)), (1 << (a_bits - 1)) - 1
    codes = bytearray(m * k)
    for i, (value,) in enumerate(F32.iter_unpack(data)):
        scale = factors[i % k // K_GROUP]
        if not isfinite(value) or (scale == 0 and value != 0):
            raise ValueError("non-finite activation or nonzero value at a zero scale")
        code = round(value / scale) if scale else 0
        codes[i] = min(upper, max(lower, code)) & 255
    return pack_activation_codes(codes, m, k, mode, activation_scales=factors, layout=layout)


def prepare_activation_blocks(raw, m, k, mode):
    """Read GGML A blocks when each K-group scale is shared by all M rows."""
    _count(m, "M")
    groups = group_count(k, mode)
    a_bits, _ = formats(mode)
    block = 2 + K_GROUP * a_bits // 8
    source = _buffer(raw, m * groups * block, "GGML activation blocks")
    codes = bytearray(m * k)
    scales = []
    for i in range(m * groups):
        start = i * block
        scale = bytes(source[start:start + 2])
        group = i % groups
        if i < groups:
            if not isfinite(F16.unpack(scale)[0]):
                raise ValueError("non-finite activation block scale")
            scales.append(scale)
        elif scale != scales[group]:
            raise ValueError("activation K32 scales must be shared across M")
        q = source[start + 2:start + block]
        if a_bits == 4:
            q = bytes(((value & 15) - 8) & 255 for value in q) + bytes(((value >> 4) - 8) & 255 for value in q)
        codes[i * K_GROUP:(i + 1) * K_GROUP] = q
    return pack_activation_codes(codes, m, k, mode, activation_scales=tuple(F16.unpack(s)[0] for s in scales))


def _adjacent_q4(raw):
    pairs = tuple(zip(raw[::2], raw[1::2], strict=True))
    low = bytes(((a & 15) | ((b & 15) << 4)) ^ 136 for a, b in pairs)
    high = bytes(((a >> 4) | (b & 240)) ^ 136 for a, b in pairs)
    return low + high


def _scalar_shard(source, count, physical, groups, width, factors, scale_dtype):
    block = 2 + width
    scalar_bytes = scale_bytes(scale_dtype)
    weights = bytearray(physical * groups * width)
    scales = bytearray(physical * groups * scalar_bytes)
    for row in range(count):
        tile, lane = divmod(row, K_GROUP)
        for group in range(groups):
            offset = (row * groups + group) * block
            code = source[offset + 2:offset + block]
            index = tile * groups + group
            position = index * width * K_GROUP + lane
            weights[position:position + width * K_GROUP:K_GROUP] = code if width == 32 else _adjacent_q4(code)
            sc = (index * K_GROUP + lane) * scalar_bytes
            scales[sc:sc + scalar_bytes] = _scaled_weight(source[offset:offset + 2], factors[group], scale_dtype)
    return bytes(weights), bytes(scales)


def _numpy_shard(np, source, count, physical, groups, width, factors, scale_dtype):
    blocks = np.frombuffer(source, dtype=np.uint8).reshape(count, groups, 2 + width)
    source_scale = blocks[:, :, :2].copy().view("<f2").reshape(count, groups)
    if not np.isfinite(source_scale).all():
        raise ValueError("non-finite packed weight scale")
    target_dtype = "<f2" if scale_dtype == "f16" else "<f4"
    if scale_dtype == "f16" and all(value == 1.0 for value in factors):
        scaled = source_scale
    else:
        combined = source_scale.astype(np.float64) * np.asarray(factors, dtype=np.float64)
        with np.errstate(over="ignore", under="ignore"):
            scaled = combined.astype(target_dtype)
        if not np.isfinite(scaled).all():
            raise (ScaleNeedsFP32 if scale_dtype == "f16" else ValueError)(f"combined block scale exceeds {scale_dtype.upper()}")
        if scale_dtype == "f16" and not np.equal(scaled, combined).all():
            raise ScaleNeedsFP32("combined block scale is not exactly representable in FP16")
    scale_panel = np.zeros((physical, groups), dtype=target_dtype)
    scale_panel[:count] = scaled
    q = blocks[:, :, 2:]
    codes = np.zeros((physical, groups, width), dtype=np.uint8)
    if width == 32:
        codes[:count] = q
    else:
        even, odd = q[:, :, ::2], q[:, :, 1::2]
        codes[:count, :, :8] = ((even & 15) | (odd << 4)) ^ 136
        codes[:count, :, 8:] = ((even >> 4) | (odd & 240)) ^ 136
    tiles = physical // K_GROUP
    return (codes.reshape(tiles, K_GROUP, groups, width).transpose(0, 2, 3, 1).tobytes(),
            scale_panel.reshape(tiles, K_GROUP, groups).transpose(0, 2, 1).tobytes())


def _shard_packer(use_numpy, blocks):
    if use_numpy is not None and type(use_numpy) is not bool:
        raise ValueError("use_numpy must be True, False or None")
    if use_numpy or (use_numpy is None and blocks >= NUMPY_AUTO_BLOCKS):
        try:
            import numpy as np
        except ImportError as error:
            if use_numpy:
                raise RuntimeError("NumPy is unavailable for the requested packing path") from error
        else:
            return partial(_numpy_shard, np)
    return _scalar_shard


def prepare_weights(raw, n, k, mode, *, max_n=N_MAX, activation_scales=1.0, scale_dtype="f16", use_numpy=None):
    """Reorder GGML W4_0/W8_0 blocks into reusable native N32/K32 shards."""
    _count(n, "N")
    groups = group_count(k, mode)
    if type(max_n) is not int or not N_ALIGN <= max_n <= N_MAX or max_n % N_ALIGN:
        raise ValueError("max_n must be a supported physical N multiple of 128")
    _, w_bits = formats(mode)
    width = K_GROUP * w_bits // 8
    block = 2 + width
    source = _buffer(raw, n * groups * block, "GGML weights")
    factors = _factors(activation_scales, groups)
    scale_bytes(scale_dtype)
    pack_shard = _shard_packer(use_numpy, n * groups)
    shards = []
    for start in range(0, n, max_n):
        count = min(max_n, n - start)
        physical = (count + N_ALIGN - 1) // N_ALIGN * N_ALIGN
        raw_shard = source[start * groups * block:(start + count) * groups * block]
        weights, scales = pack_shard(raw_shard, count, physical, groups, width, factors, scale_dtype)
        shards.append(WeightShard(start, count, physical, weights, scales))
    return Weights(n, k, mode, factors, tuple(shards), scale_dtype)


def projection_tiles(activations, weights):
    """Return row-tile-major, N-shard-minor launch geometry and logical offsets."""
    _count(activations.m, "M")
    _count(weights.n, "N")
    a_bits, _ = formats(weights.mode)
    if (activations.k != weights.k or activations.bits != a_bits
            or not _same_factors(activations.activation_scales, weights.activation_scales)):
        raise ValueError("activation and packed weight contract differs")
    groups = group_count(weights.k, weights.mode)
    if len(activations.activation_scales) != groups:
        raise ValueError("activation scale count differs from the K32 extent")
    next_col = 0
    for shard in weights.shards:
        minimum_n = (shard.n + N_ALIGN - 1) // N_ALIGN * N_ALIGN
        if not (shard.column_start == next_col and 0 < shard.n <= shard.kernel_n == minimum_n):
            raise ValueError("weight shard coverage differs from logical columns")
        next_col += shard.n
    if next_col != weights.n:
        raise ValueError("weight shard coverage differs from logical N")
    tiles = []
    next_row = 0
    for ai, act in enumerate(activations.tiles):
        if act.row_start != next_row or act.m <= 0:
            raise ValueError("activation tile coverage differs from logical rows")
        next_row += act.m
        for wi, weight in enumerate(weights.shards):
            args = (act.m, weight.kernel_n, groups, weights.mode, ORDERED)
            sizes = spans(args, scale_dtype=weights.scale_dtype, layout=activations.layout)
            if (len(act.x), len(weight.w), len(weight.scales)) != sizes[:3]:
                raise ValueError("packed flow payload does not match the physical shape")
            tiles.append(ProjectionTile(ai, wi, act.row_start, weight.column_start, weight.n, args, weights.scale_dtype))
    if next_row != activations.m:
        raise ValueError("activation tile coverage differs from logical M")
    return tuple(tiles)


def _view(value, owner, size):
    if (not isinstance(value, View) or value.owner != owner
            or any(type(field) is not int for field in (value.owner, value.allocation, value.offset, value.size))
            or value.allocation < 0 or value.offset < 0 or value.offset % ALIGNMENT or value.size < size):
        raise ValueError("packed flow needs aligned, local and sufficiently large views")
    return replace(value, size=size)


def plan_projection(owner, activations, weights, activation_views, weight_views, output_views):
    """Bind prepared tiles to existing local storage and emit typed lowering inputs.

    Weight views are (w, scales) pairs in shard order. Output views follow
    projection_tiles(). Call commands.lower with KERNELS and real capacities.
    """
    tiles = projection_tiles(activations, weights)
    if (type(owner) is not int or owner < 0 or len(activation_views) != len(activations.tiles)
            or len(weight_views) != len(weights.shards) or len(output_views) != len(tiles)):
        raise ValueError("packed flow view count or owner")
    sources = [_view(value, owner, len(tile.x))
               for value, tile in zip(activation_views, activations.tiles, strict=True)]
    parameters = [(_view(w, owner, len(shard.w)), _view(s, owner, len(shard.scales)))
                  for (w, s), shard in zip(weight_views, weights.shards, strict=True)]
    destinations = [_view(y, owner, spans(tile.arguments, scale_dtype=tile.scale_dtype)[-1])
                    for y, tile in zip(output_views, tiles, strict=True)]
    inputs = sources + [view for pair in parameters for view in pair]
    for i, dst in enumerate(destinations):
        if any(overlaps(dst, other) for other in inputs) or any(overlaps(dst, prior) for prior in destinations[:i]):
            raise ValueError("packed flow output aliases an input or another tile")
    signatures = SIGNATURES if weights.scale_dtype == "f16" else FP32_SIGNATURES
    if activations.layout == "compact":
        signatures = COMPACT_SIGNATURES
    signature = signatures[weights.mode]
    return tuple(Operation(owner, signature, (sources[tile.activation_index], *parameters[tile.weight_index],
                                               y, *tile.arguments))
                 for tile, y in zip(tiles, destinations, strict=True))


def assemble_output(activations, weights, payloads):
    """Stitch padded FP32 rows from all tiles without arithmetic."""
    output = bytearray(activations.m * weights.n * 4)
    for tile, payload in zip(projection_tiles(activations, weights), payloads, strict=True):
        m, physical, _, _, _ = tile.arguments
        raw = _buffer(payload, m * physical * 4, "packed flow output")
        for row in range(m):
            start = ((tile.row_start + row) * weights.n + tile.column_start) * 4
            offset = row * physical * 4
            output[start:start + tile.n * 4] = raw[offset:offset + tile.n * 4]
    return bytes(output)


def reference_fp32(activations, raw_weights, n, mode, *, row_start=0, rows=None,
                   column_start=0, columns=None, scale_dtype="f16"):
    """Independent ordered FP32 oracle over dense source codes and GGML blocks."""
    _count(n, "N")
    groups = group_count(activations.k, mode)
    a_bits, w_bits = formats(mode)
    scale_bytes(scale_dtype)
    if activations.bits != a_bits or len(activations.activation_scales) != groups:
        raise ValueError("activation mode mismatch in FP32 reference")
    rows = activations.m - row_start if rows is None else rows
    columns = n - column_start if columns is None else columns
    if not (0 <= row_start < row_start + rows <= activations.m and 0 <= column_start < column_start + columns <= n):
        raise ValueError("invalid reference slice")
    block = 2 + K_GROUP * w_bits // 8
    raw = _buffer(raw_weights, n * groups * block, "GGML weights")
    k = activations.k
    a = [tuple(SIGNED8[value] for value in activations.codes[row * k:(row + 1) * k])
         for row in range(row_start, row_start + rows)]
    result = bytearray(rows * columns * 4)
    for col in range(columns):
        panels = []
        for g, activation_scale in enumerate(activations.activation_scales):
            offset = ((column_start + col) * groups + g) * block
            product = F16.unpack_from(raw, offset)[0] * activation_scale
            if scale_dtype == "f32":
                factor = _f32(product)
            else:
                factor = F16.unpack(F16.pack(product))[0]
                if factor != product:
                    raise ValueError("reference combined block scale is not exactly representable in FP16")
            if not isfinite(factor):
                raise ValueError("reference combined block scale is non-finite")
            q = raw[offset + 2:offset + block]
            if w_bits == 8:
                codes = tuple(SIGNED8[value] for value in q)
            else:
                codes = tuple((value & 15) - 8 for value in q) + tuple((value >> 4) - 8 for value in q)
            panels.append((factor, codes))
        for local, x in enumerate(a):
            total = 0.0
            for g, (factor, codes) in enumerate(panels):
                left = x[g * K_GROUP:(g + 1) * K_GROUP]
                dot = sum(u * v for u, v in zip(left, codes, strict=True))
                term = _f32(dot * factor)
                total = term if g == 0 else _f32(total + term)
            F32.pack_into(result, (local * columns + col) * 4, total)
    return bytes(result)


def reference_tile(activations, weights, raw_weights, tile):
    """Produce one padded y.bin for the guarded flow host comparison."""
    if tile.scale_dtype != weights.scale_dtype:
        raise ValueError("reference tile scale dtype differs from its weights")
    m, n, _, mode, _ = tile.arguments
    logical = reference_fp32(activations, raw_weights, weights.n, mode, row_start=tile.row_start,
                             rows=m, column_start=tile.column_start, columns=tile.n, scale_dtype=tile.scale_dtype)
    row_bytes = tile.n * 4
    zero = bytes((n - tile.n) * 4)
    return b"".join(logical[i * row_bytes:(i + 1) * row_bytes] + zero for i in range(m))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--mode", type=int, choices=MODE_BITS, required=True)
    for dim in ("m", "n", "k"):
        parser.add_argument("--" + dim, type=int, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--activations", type=Path, required=True)
    parser.add_argument("--activation-format", choices=("f32", "codes", "blocks"), default="f32")
    parser.add_argument("--activation-scale", type=float, default=None)
    parser.add_argument("--scale-dtype", choices=("f16", "f32"), default="f16")
    parser.add_argument("--weight-packing", choices=("auto", "scalar", "numpy"), default="auto")
    parser.add_argument("--max-n", type=int, default=N_MAX)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", action="store_true")
    options = parser.parse_args()
    raw_a, raw_w = options.activations.read_bytes(), options.weights.read_bytes()
    if options.activation_format == "blocks":
        if options.activation_scale is not None:
            parser.error("GGML activation blocks provide their own scales")
        a = prepare_activation_blocks(raw_a, options.m, options.k, options.mode)
    else:
        packer = prepare_activations if options.activation_format == "f32" else pack_activation_codes
        scale = 1.0 if options.activation_scale is None else options.activation_scale
        a = packer(raw_a, options.m, options.k, options.mode, activation_scales=scale)
    w = prepare_weights(raw_w, options.n, options.k, options.mode, max_n=options.max_n,
                        activation_scales=a.activation_scales, scale_dtype=options.scale_dtype,
                        use_numpy={"auto": None, "scalar": False, "numpy": True}[options.weight_packing])
    tiles = projection_tiles(a, w)
    options.output.mkdir()
    files = {}

    def write(name, data):
        path = options.output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        files[name] = dict(bytes=len(data), sha256=sha256(data).hexdigest())
        return name

    sources = [write(f"a{i:04}/x.bin", a_tile.x) for i, a_tile in enumerate(a.tiles)]
    weights = [(write(f"n{i:04}/w.bin", shard.w), write(f"n{i:04}/scale.bin", shard.scales))
               for i, shard in enumerate(w.shards)]
    launches = []
    for i, tile in enumerate(tiles):
        x = sources[tile.activation_index]
        data, scales = weights[tile.weight_index]
        ref = write(f"out{i:04}/ref.bin", reference_tile(a, w, raw_w, tile)) if options.reference else None
        launches.append(dict(row_start=tile.row_start, column_start=tile.column_start, logical_n=tile.n,
                             x=x, w=data, scale=scales, ref=ref, args=tile.arguments,
                             y_bytes=spans(tile.arguments, scale_dtype=tile.scale_dtype)[-1]))
    manifest = dict(schema=1, symbol=SYMBOL, clusters=CLUSTERS, cores=CORES, m=a.m, n=w.n, k=w.k,
                    mode=w.mode, scale_dtype=w.scale_dtype, activation_scales=a.activation_scales,
                    files=files, launches=launches)
    (options.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
