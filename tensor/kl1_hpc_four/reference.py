# SPDX-License-Identifier: Apache-2.0
"""Dense independent projection arithmetic from original GGML Q8_0 blocks."""

from .contract import DIGITS, GROUP, SLICE_GROUPS, TOKENS, pack_spans, positional, product_spans


def project_reference(raw, weights, shape):
    """Return live ordered FP32 and direct FP64 matrices with shape (4, N).

    Weights must contain the original row-major Q8_0 blocks including any
    padded output columns. The reference never reads residency-packed weights
    or packed activation bytes. A rejected activation token has an all-zero
    ordered row and a NaN direct row.
    """
    import numpy as np

    tokens, n, groups, _ = shape
    product_spans(shape)
    if len(raw) != pack_spans((tokens, groups))[0] or len(weights) != n * groups * (GROUP + 2):
        raise ValueError("four-token reference input extent")
    values = np.frombuffer(raw, dtype="<f4").reshape(TOKENS, groups, GROUP)
    block = np.dtype([("scale", "<f2"), ("code", "i1", (GROUP,))])
    columns = np.frombuffer(weights, dtype=block).reshape(n, groups)
    scales = columns["scale"].astype(np.float32)
    if not np.isfinite(scales).all():
        raise ValueError("four-token reference requires finite weight scales")

    ordered = np.zeros((TOKENS, n), dtype=np.float32)
    direct = np.zeros((TOKENS, n), dtype=np.float64)
    valid = np.ones(TOKENS, dtype=bool)
    for first in range(0, groups, SLICE_GROUPS):
        stop = first + SLICE_GROUPS
        digits = np.zeros((TOKENS, DIGITS, SLICE_GROUPS, GROUP), dtype=np.int32)
        powers = np.zeros(TOKENS, dtype=np.int32)
        for token in range(TOKENS):
            try:
                parts, powers[token] = positional(values[token, first:stop].ravel().tolist())
            except ValueError:
                valid[token] = False
                continue
            digits[token] = np.asarray(parts).reshape(DIGITS, SLICE_GROUPS, GROUP)

        subtotal = np.zeros((TOKENS, DIGITS, n), dtype=np.float32)
        for stripe, group in enumerate(range(first, stop)):
            code = columns[:, group]["code"]
            dot = digits[:, :, stripe] @ code.T.astype(np.int32)
            weighted = dot.astype(np.float32) * scales[:, group]
            if stripe:
                subtotal += weighted
            else:
                subtotal[:] = weighted
            direct += (values[:, group].astype(np.float64) @ code.T.astype(np.float64)) * scales[:, group]

        power = powers[:, None]
        hi, lo, fine = (subtotal[:, digit].astype(np.float64) for digit in range(DIGITS))
        pair = (np.ldexp(hi, power) + np.ldexp(lo, power - 7)).astype(np.float32)
        piece = (pair + np.ldexp(fine, power - 14)).astype(np.float32)
        if first:
            ordered += piece
        else:
            ordered[:] = piece
    ordered[~valid] = 0.0
    direct[~valid] = np.nan
    return ordered, direct
