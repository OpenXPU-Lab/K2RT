# SPDX-License-Identifier: Apache-2.0
"""Pair compact SDNN activation rows to retain a second INT8 residual."""

from dataclasses import dataclass
from math import frexp, fsum, isfinite, ldexp
from struct import Struct, iter_unpack

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, check_launch, overlaps
from compiler.v04.packed_graph import compile_card
from compiler.v04.packed_math import Activations, KERNELS_COMPACT, pack_activation_codes
from tensor.kl1_flow9.contract import K_GROUP, MODE_BITS, group_count


F32, F16 = Struct("<f"), Struct("<e")
WEIGHT_MODES = frozenset((16, 18))
RESIDUAL_BITS = 7
MIN_POWER, MAX_POWER = -80, 64


def f32(value):
    return F32.unpack(F32.pack(value))[0]


@dataclass(frozen=True)
class Tile:
    row_start: int
    exponents: tuple[int, ...]
    activations: Activations


@dataclass(frozen=True)
class Rows:
    main: tuple[tuple[int, ...], ...]
    residual: tuple[tuple[int, ...], ...]
    exponents: tuple[int, ...]


def planar(values):
    if not values or not all(map(isfinite, values)):
        raise ValueError("residual activation requires finite, nonempty FP32 rows")
    peak = max(map(abs, values))
    shift = frexp(peak)[1] - 7 if peak else 0
    if peak and ldexp(peak, -shift) >= 127.5:
        shift += 1
    if not MIN_POWER <= shift <= MAX_POWER:
        raise ValueError("residual activation power-of-two scale exceeds the reviewed range")
    normalized = tuple(ldexp(x, -shift) for x in values)
    hi = tuple(round(x) for x in normalized)
    lo = tuple(round(ldexp(x - q, RESIDUAL_BITS)) for x, q in zip(normalized, hi, strict=True))
    return hi, lo, shift


def encode(raw, m, k):
    if type(m) is not int or type(k) is not int or m < 1 or k < 1 or len(raw) != m * k * F32.size:
        raise ValueError("residual activation must contain exactly M by K FP32")
    values = tuple(v for (v,) in iter_unpack("<f", raw))
    hi, lo, exp = zip(*(planar(values[row * k:(row + 1) * k]) for row in range(m)), strict=True)
    return Rows(hi, lo, exp)


def tiles(raw, m, k, mode):
    if mode not in WEIGHT_MODES:
        raise ValueError("paired activations require W4 or W8")
    groups = group_count(k, mode)
    row_limit = min(16, 32 // groups)
    if row_limit == 0:
        raise ValueError("K is too wide for a pair of compact activation rows")
    data = encode(raw, m, k)
    for first in range(0, m, row_limit):
        last = min(m, first + row_limit)
        paired = tuple(pair for hi, lo in zip(data.main[first:last], data.residual[first:last], strict=True)
                       for pair in (hi, lo))
        codes = bytes(v & 255 for pair in paired for v in pair)
        a8 = pack_activation_codes(codes, len(paired), k, mode, layout="compact")
        if len(a8.tiles) != 1:
            raise ValueError("compact planner split an activation pair")
        yield Tile(first, data.exponents[first:last], a8)


def compile_resident_input(raw, m, k, mode, matrices, owners, **policy):
    """Reuse the native packed graph for FP32 input known when binding the graph.

    Return the physical paired-row plans and logical output row scales. The
    caller combines adjacent physical outputs. The consumer model never
    duplicates the weights to express the lower activation row.
    """
    weights = tuple(matrices)
    if not weights or any((w.k, w.mode) != (k, mode) for w in weights):
        raise ValueError("residual projection weight geometry")
    owners = tuple(owners)
    return tuple((tile, compile_card(tile.activations, weights, owners, **policy))
                 for tile in tiles(raw, m, k, mode))


def pack_spans(args):
    m, k, stride = args
    if not (1 <= m <= 16 and 32 <= k <= 1024 and not k % 32 and 2 * m * (k // 32) <= 64
            and k <= stride <= 4096 and not stride % 32):
        raise ValueError("paired resident pack shape")
    pitch = (2 * m + 3) & ~3
    return ((m - 1) * stride + k) * 4, ((k // 32 - 1) * pitch + 32) * 32, 64 * m


def merge_spans(args):
    m, n, shift = args
    if not 1 <= m <= 16 or not 128 <= n <= 4096 or n % 128 or not 0 <= shift <= 16:
        raise ValueError("paired resident merge shape")
    return 2 * m * n * 4, m * 64, m * n * 4


PACK = Kernel(Signature("paired_activation_pack", ("f32", "s8", "s8"), ("row_major", "compact")),
              "k2rt_residual15_pack", (BUFFER,) * 3 + (U32,) * 3, 4, 16,
              frozenset({"kl1.cl4.core16"}), pack_spans)
MERGE = Kernel(Signature("paired_activation_merge", ("f32", "f32"), ("row_major", "row_major")),
               "k2rt_residual15_merge", (BUFFER,) * 3 + (U32,) * 3, 4, 16,
               PACK.capabilities, merge_spans)


def resident_sequence(pd, source, codes, meta, weights, scales, partial, output, shape, capacities):
    """Lower one padded output panel without host staging the activation.

    Shape is (logical rows, K, source stride, physical N, W mode, post-shift).
    K32 weight scales are unchanged. Only the input codes and output row count
    use the paired layout. The caller must keep every view live through use.
    """
    m, k, stride, n, mode, shift = shape
    if mode not in WEIGHT_MODES:
        raise ValueError("paired activation projection mode")
    compact = KERNELS_COMPACT[tuple(MODE_BITS).index(mode)]
    views = (source, codes, meta, weights, scales, partial, output)
    if any(overlaps(a, b) for i, a in enumerate(views) for b in views[i + 1:]):
        raise ValueError("paired resident operand alias")
    pack = Launch(pd, PACK, (source, codes, meta, m, k, stride))
    project = Launch(pd, compact, (codes, weights, scales, partial, 2 * m, n, k // 32, mode, 1))
    merge = Launch(pd, MERGE, (partial, meta, output, m, n, shift))
    for launch in (pack, project, merge):
        check_launch(launch, launch.kernel, capacities)
    return pack, project, merge


def combine(upper, lower, exponent, post_shift=0):
    """Scale two native FP32 dot products in a fixed order."""
    return f32(ldexp(upper, exponent + post_shift) + ldexp(lower, exponent + post_shift - RESIDUAL_BITS))


def raw_columns(raw, n, k, mode):
    if mode not in WEIGHT_MODES:
        raise ValueError("residual projection accepts W4 or W8")
    groups = group_count(k, mode)
    width = K_GROUP if mode == 16 else K_GROUP // 2
    pitch = F16.size + width
    if len(raw) != n * groups * pitch or n < 1:
        raise ValueError("residual projection packed W4/W8 size")
    result = []
    for index in range(0, len(raw), pitch):
        scale = F16.unpack_from(raw, index)[0]
        if not isfinite(scale):
            raise ValueError("non-finite weight block scale")
        payload = raw[index + F16.size:index + pitch]
        if mode == 16:
            codes = tuple((x ^ 128) - 128 for x in payload)
        else:
            codes = tuple((x & 15) - 8 for x in payload) + tuple((x >> 4) - 8 for x in payload)
        result.append((scale, codes))
    return tuple(tuple(result[i:i + groups]) for i in range(0, len(result), groups))


def dot(codes, weights):
    total = 0.0
    for group, (scale, wg) in enumerate(weights):
        dot_i32 = sum(a * b for a, b in zip(codes[group * K_GROUP:(group + 1) * K_GROUP], wg, strict=True))
        total = f32(total + f32(scale * dot_i32))
    return total


def project_reference(raw, m, k, weights, n, mode, *, post_shift=0):
    """Return ordered two-plane FP32 output and a direct Float64 dot oracle."""
    encoded = encode(raw, m, k)
    columns = raw_columns(weights, n, k, mode)
    real = tuple(v for (v,) in iter_unpack("<f", raw))
    out, exact = [], []
    for i, (hi, lo, exp) in enumerate(zip(encoded.main, encoded.residual, encoded.exponents, strict=True)):
        for col in columns:
            out.append(combine(dot(hi, col), dot(lo, col), exp, post_shift))
            exact.append(ldexp(fsum(scale * fsum(x * w for x, w in zip(
                real[i * k + g * K_GROUP:i * k + (g + 1) * K_GROUP], group, strict=True))
                                    for g, (scale, group) in enumerate(col)), post_shift))
    return tuple(out), tuple(exact)
