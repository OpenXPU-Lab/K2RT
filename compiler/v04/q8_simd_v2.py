"""Resource-based lowering for guarded KL1 Q8_0 SIMD panels."""
from dataclasses import replace

from .commands import BUFFER, U32, Kernel, Operation, Signature, View, overlaps


ROW_GROUP, K_TILE, TOKEN_TILE = 32, 128, 32
RAW = Signature("project", ("q8_0", "f32", "f32"), ("row-block32", "row-major", "row-major"))
PANEL = Signature(RAW.operation, RAW.types, ("group32-tile128-q8_0", *RAW.layout[1:]))
SIMD = tuple(Signature("project_simd_v2_" + phase, PANEL.types, PANEL.layout) for phase in ("decode", "prefill"))
FEATURES = frozenset({"kl1.cl4.core16", "kl1.le", "kl1.global.dma"})


def spans(n, k, t, y_pitch):
    if (any(type(value) is not int or not 0 < value < 1 << 32 for value in (n, k, t, y_pitch)) or
       n % ROW_GROUP or k % K_TILE or y_pitch < n or y_pitch % ROW_GROUP):
        raise ValueError("KL1 Q8 panel geometry or stride")
    sizes = n * (k // 32) * 34, t * k * 4, ((t - 1) * y_pitch + n) * 4
    if any(size > 1 << 32 for size in sizes):
        raise ValueError("KL1 pointer span exceeds a 4 GiB aperture")
    return sizes


def variant_spans(args, decode):
    n, k, t, y_pitch = args
    if (t == 1) != decode or t > TOKEN_TILE:
        raise ValueError("token tile exceeds the local accumulator shape")
    return spans(n, k, t, y_pitch)


KERNELS = tuple(Kernel(signature, "k2rt_v04_q8_simd_v2_" + phase, (BUFFER,) * 3 + (U32,) * 4, 4, 16,
                       FEATURES, lambda args, decode=i == 0: variant_spans(args, decode))
                for i, (signature, phase) in enumerate(zip(SIMD, ("decode", "prefill"), strict=True)))


def eligible(n, k, t, max_terms):
    try:
        spans(n, k, t, n)
    except ValueError:
        return False
    return type(max_terms) is int and max_terms >= ROW_GROUP * k


def specialize_projection(operation, max_terms):
    if not isinstance(operation, Operation) or operation.signature != PANEL:
        raise ValueError("expected a losslessly packed row-major projection")
    w, x, y, n, k, t = operation.arguments
    if not eligible(n, k, t, max_terms):
        raise ValueError("shape or device work budget does not admit one output group")
    lengths = spans(n, k, t, n)
    views = (w, x, y)
    if any(not isinstance(view, View) or view.owner != operation.owner or view.offset < 0 or view.offset % 64 or view.size < length
           for view, length in zip(views, lengths, strict=True)) or any(overlaps(view, y) for view in (w, x)):
        raise ValueError("projection needs aligned, local and non-overlapping output views")
    result = []
    limit_t = min(TOKEN_TILE, max_terms // (ROW_GROUP * k))
    for token in range(0, t, limit_t):
        count_t = min(limit_t, t - token)
        limit_n = max_terms // (count_t * k * ROW_GROUP) * ROW_GROUP
        for row in range(0, n, limit_n):
            count_n = min(limit_n, n - row)
            weight_bytes, activation_bytes, output_bytes = spans(count_n, k, count_t, n)
            packed = replace(w, offset=w.offset + row * (k // 32) * 34, size=weight_bytes)
            data = replace(x, offset=x.offset + token * k * 4, size=activation_bytes)
            dst = replace(y, offset=y.offset + (token * n + row) * 4, size=output_bytes)
            result.append(Operation(operation.owner, SIMD[count_t != 1], (packed, data, dst, count_n, k, count_t, n)))
    return tuple(result)


def validate_panel_scales(data):
    import numpy as np

    if not data or len(data) % 34:
        raise ValueError("incomplete packed Q8_0 block")
    blocks = np.frombuffer(data, dtype="u1").reshape(-1, 34)
    if np.any((blocks[:, 1] & 0x7c) == 0x7c):
        raise ValueError("non-finite Q8_0 scale")
