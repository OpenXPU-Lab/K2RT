# SPDX-License-Identifier: Apache-2.0
"""Exact numerical admission for compact native K32 reductions."""
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache, reduce
from hashlib import sha256
from operator import or_
from struct import iter_unpack, pack
from threading import Lock

from tensor.kl1_flow9.contract import formats, spans


ORDERED = 1
EXACT_TREE = 2
SHARED_SCALE = 3
FP32_INT_LIMIT = 1 << 24
SHARED_IMAGE_SHA256 = "de560527ef574966c8580e89856abb9b053a7ce5338da027e2e9a900d5df9b61"
IMAGE_FAMILY = {ORDERED: "flow9-compact", EXACT_TREE: "flow9-compact", SHARED_SCALE: "reduce11-shared"}
ABS_I8 = bytes(abs(x if x < 128 else x - 256) for x in range(256))
NIBBLE_ABS = tuple(abs(x if x < 8 else x - 16) for x in range(16))
ABS_I4X2 = bytes(NIBBLE_ABS[x & 15] + NIBBLE_ABS[x >> 4] for x in range(256))
_PROOF_CACHE_LIMIT = 64
_PROOF_CACHE = OrderedDict()
_PROOF_LOCK = Lock()


@dataclass(frozen=True)
class Decision:
    shape: tuple[int, int, int, int, int]
    weights_sha256: str
    scale_sha256: str
    scales: bytes
    bound: int | None

    @property
    def image_family(self):
        return IMAGE_FAMILY[self.shape[-1]]

    @property
    def operand_scale_sha256(self):
        return sha256(self.scales).hexdigest()


def compact_spans(shape):
    """Order 2 preserves all four spans. Order 3 binds one FP16 coefficient per physical column."""
    if len(shape) != 5 or type(shape[-1]) is not int or shape[-1] not in IMAGE_FAMILY:
        raise ValueError("unsupported K32 reduction order")
    x, w, s, y = spans((*shape[:4], ORDERED), scale_dtype="f16", layout="compact")
    _, n, groups, mode, order = shape
    if order == EXACT_TREE and (mode != 19 or groups < 2):
        raise ValueError("exact tree requires A4W4 and at least two groups")
    if order == SHARED_SCALE and groups < 2:
        raise ValueError("shared scale requires at least two groups")
    return x, w, 2*n if order == SHARED_SCALE else s, y


@lru_cache(maxsize=9, typed=True)
def bound_spans(mode, order):
    """Homogeneous physical span callback for one specialized kernel signature."""
    formats(mode)
    if type(order) is not int or order not in IMAGE_FAMILY or order == EXACT_TREE and mode != 19:
        raise ValueError("unsupported K32 reduction signature")

    def require_signature(shape):
        if tuple(shape[3:]) != (mode, order):
            raise ValueError("K32 mode or order differs from the specialized signature")
        return compact_spans(shape)

    return require_signature


def calibrated_tree(shape):
    """Physical resident shapes with a measured benefit for automatic selection."""
    m, n, groups, mode, order = shape
    return m == 1 and n in (2048, 4096) and groups == 64 and mode == 19 and order == ORDERED


def _scale_units(word):
    """Decode a binary16 coefficient into an integer multiple of 2**-24."""
    exponent = (word >> 10) & 31
    significand = word & 1023
    if exponent == 31:
        raise ValueError("nonfinite K32 coefficient")
    magnitude = ((1024 + significand) << (exponent-1)) if exponent else significand
    return -magnitude if word & 32768 else magnitude


def _scalar_proof(shape, weights, scales, can_share):
    _, n, g, mode, _ = shape
    activation_bits, weight_bits = formats(mode)
    activation_limit = 1 << (activation_bits - 1)
    width = 32 * weight_bits // 8
    weights = weights.translate(ABS_I8 if weight_bits == 8 else ABS_I4X2)
    scale_words = tuple(word for word, in iter_unpack("<H", scales))
    units = tuple(abs(_scale_units(word)) for word in scale_words)
    weighted_limit, shared = 0, bytearray() if can_share else None
    group_bytes = 32 * width
    tile_bytes = g * group_bytes
    for tile in range(n // 32):
        start, stop = tile * 32 * g, (tile + 1) * 32 * g
        start_weight, stop_weight = tile * tile_bytes, (tile + 1) * tile_bytes
        for lane in range(32):
            coefficients = units[start + lane:stop:32]
            grid = reduce(or_, coefficients)
            if not grid and shared is None:
                continue
            offsets = range(start_weight + lane, stop_weight, group_bytes)
            if shared is None:
                magnitude = sum(c * sum(weights[i:i + group_bytes:32]) for i, c in zip(offsets, coefficients))
            else:
                masses = tuple(sum(weights[i:i + group_bytes:32]) for i in offsets)
                magnitude = sum(c * mass for c, mass in zip(coefficients, masses, strict=True))
                words = scale_words[start + lane:stop:32]
                mass = sum(masses)
                word = 0x3c00 if words[0] == 0 and mass == 0 else words[0]
                if (len(set(words)) != 1 or not 0x0400 <= word < 0x7c00
                        or activation_limit * mass > FP32_INT_LIMIT):
                    shared = None
                else:
                    shared.extend(pack("<H", word))
            if grid:
                weighted_limit = max(weighted_limit, activation_limit * magnitude // (grid & -grid))
    return weighted_limit, bytes(shared) if shared is not None and weighted_limit <= FP32_INT_LIMIT else None


def _vector_proof(np, shape, weights, scales, can_share):
    _, n, g, mode, _ = shape
    activation_bits, weight_bits = formats(mode)
    activation_limit = 1 << (activation_bits - 1)
    words = np.frombuffer(scales, dtype="<u2").reshape(n // 32, g, 32)
    exponents = ((words >> 10) & 31).astype(np.uint64)
    if (exponents == 31).any():
        raise ValueError("nonfinite K32 coefficient")
    mantissas = (words & 1023).astype(np.uint64)
    units = np.where(exponents != 0, (mantissas + 1024) << (np.maximum(exponents, 1) - 1), mantissas)
    grid = np.bitwise_or.reduce(units, axis=1)
    quantum = grid & np.bitwise_not(grid - 1)
    payload = weights.translate(ABS_I8 if weight_bits == 8 else ABS_I4X2)
    masses = np.frombuffer(payload, dtype=np.uint8).reshape(n // 32, g, 4*weight_bits, 32).sum(axis=2, dtype=np.uint64)
    # ABI bounds give weighted sums below 2**57 before multiplication by the activation limit.
    weighted = (units*masses).sum(axis=1) // np.maximum(quantum, 1) * activation_limit
    bound = int(weighted.max())
    shared = None
    if can_share and bound <= FP32_INT_LIMIT:
        first = words[:, 0, :]
        mass = masses.sum(axis=1)
        positive = np.where((first == 0) & (mass == 0), 0x3c00, first)
        if ((words == first[:, None, :]).all() and ((0x0400 <= positive) & (positive < 0x7c00)).all()
                and (mass * activation_limit <= FP32_INT_LIMIT).all()):
            shared = positive.astype("<u2").tobytes()
    return bound, shared


def _uniform_proof(shape, weights, scales):
    """Collapse repeated K32 coefficients before scanning the packed code masses.

    Return None if any lane needs the general proof. Entries in a 32-column
    panel may differ from one another. Only the group axis must be constant.
    """
    _, n, groups, mode, _ = shape
    stride = groups * 64
    for p in range(0, len(scales), stride):
        if scales[p:p + stride] != scales[p:p + 64] * groups:
            return None
    a, w = formats(mode)
    peak = 1 << (a - 1)
    payload = weights.translate(ABS_I8 if w == 8 else ABS_I4X2)
    width = 32 * groups * 4 * w
    bound = 0
    result = bytearray(2 * n)
    for panel in range(n // 32):
        off = panel * stride
        codes = payload[panel * width:(panel + 1) * width]
        for lane, (word,) in enumerate(iter_unpack("<H", scales[off:off + 64])):
            mass = sum(codes[lane::32])
            if word == 0 and mass == 0:
                word = 0x3c00
            if not 0x0400 <= word < 0x7c00:
                return None
            units = _scale_units(word)
            # Every partial is an integer on this column's dyadic grid.
            bound = max(bound, peak * mass * (units // (units & -units)))
            if bound > FP32_INT_LIMIT:
                return None
            start = panel * 64 + lane * 2
            result[start:start + 2] = pack("<H", word)
    return bound, bytes(result)


def _prove(shape, weights, scales, can_share):
    if can_share:
        fast = _uniform_proof(shape, weights, scales)
        if fast is not None:
            return fast
    if shape[1] * shape[2] >= 32768:
        try:
            import numpy as np
        except ImportError:
            pass
        else:
            return _vector_proof(np, shape, weights, scales, can_share)
    return _scalar_proof(shape, weights, scales, can_share)


def _certified_proof(shape, weights, scales, can_share, weight_sha, scale_sha):
    # The proof bounds every valid row of activation codes. Only N, K32 groups,
    # mode and the immutable operands matter after validating the launch geometry.
    key = (*shape[1:4], can_share, weight_sha, scale_sha)
    with _PROOF_LOCK:
        result = _PROOF_CACHE.get(key)
        if result is not None:
            _PROOF_CACHE.move_to_end(key)
            return result
    result = _prove(shape, weights, scales, can_share)
    bound, shared = result
    if bound <= FP32_INT_LIMIT and (shape[3] == 19 or shared is not None):
        # Retain the certificate and optional 2*N-byte shared plane only.
        with _PROOF_LOCK:
            _PROOF_CACHE[key] = result
            _PROOF_CACHE.move_to_end(key)
            if len(_PROOF_CACHE) > _PROOF_CACHE_LIMIT:
                _PROOF_CACHE.popitem(last=False)
    return result


def choose(shape, weights, scales, *, allow_mac_acc=False):
    """Select a bit-exact reduction from the actual packed operand bytes.

    Pass allow_mac_acc only for an independently admitted shared-scale image and
    hardware path. Without that evidence the exact A4W4 tree can still qualify.
    """
    shape = tuple(shape)
    if len(shape) != 5 or shape[-1] != ORDERED or type(allow_mac_acc) is not bool:
        raise ValueError("comparison input must use the ordered compact ABI")
    _, w_size, scale_size, _ = compact_spans(shape)
    weights, scales = bytes(weights), bytes(scales)
    if len(weights) != w_size or len(scales) != scale_size:
        raise ValueError("bound weights or scales differ from compact ABI spans")
    weight_sha, scale_sha = sha256(weights).hexdigest(), sha256(scales).hexdigest()
    _, _, g, mode, _ = shape
    output_scales, order, bound = scales, ORDERED, None
    if g >= 2 and (mode == 19 or allow_mac_acc):
        bound, shared = _certified_proof(shape, weights, scales, allow_mac_acc, weight_sha, scale_sha)
        if bound <= FP32_INT_LIMIT:
            if shared is not None:
                output_scales, order = shared, SHARED_SCALE
            elif mode == 19:
                order = EXACT_TREE
    return Decision((*shape[:4],order),weight_sha,scale_sha,output_scales,bound)
