# SPDX-License-Identifier: Apache-2.0
"""Dense independent partial and finish references on original GGML weights."""

from struct import unpack_from

from tensor.kl1_hpc_four.contract import positional

from .contract import finish_spans, geometry, pack_spans


def partial_reference(raw, weights, shape):
    """Return every physical K1024 partial, direct FP64 output and metadata."""
    import numpy as np

    m, n, groups, _ = shape
    finish_spans(shape)
    rows, slices, _ = geometry(m, groups)
    source_bytes, _, metadata_bytes = pack_spans((m, groups))
    if len(raw) != source_bytes or len(weights) != n * groups * 34:
        raise ValueError("dense reference requires original Q8_0 and FP32 input extents")
    values = np.frombuffer(raw, dtype="<f4").reshape(m, groups, 32)
    block = np.dtype([("scale", "<f2"), ("code", "i1", (32,))])
    columns = np.frombuffer(weights, dtype=block).reshape(n, groups)
    scales = columns["scale"].astype(np.float32)
    if not np.isfinite(scales).all():
        raise ValueError("dense reference requires finite weight scales")
    partial = np.zeros((slices, rows, n), dtype="<f4")
    direct = np.zeros((m, n), dtype=np.float64)
    metadata = np.zeros(metadata_bytes // 4, dtype="<i4").reshape(m, slices, 16)
    for part in range(slices):
        first = part * 32
        digits = np.zeros((m, 3, 32, 32), dtype=np.int32)
        local = values[:, first:first + 32].copy()
        for token in range(m):
            try:
                payload, exponent = positional(local[token].ravel().tolist())
            except ValueError:
                metadata[token, part, 1] = 1
                local[token] = 0.0
                continue
            metadata[token, part, 0] = exponent
            digits[token] = np.asarray(payload).reshape(3, 32, 32)

        subtotal = partial[part, :m * 4].reshape(m, 4, n)[:, :3]
        for stripe in range(32):
            group = first + stripe
            code = columns[:, group]["code"]
            dot = digits[:, :, stripe] @ code.T.astype(np.int32)
            weighted = dot.astype(np.float32) * scales[:, group]
            if stripe:
                subtotal += weighted
            else:
                subtotal[:] = weighted
            direct += (local[:, stripe].astype(np.float64) @ code.T.astype(np.float64)) * scales[:, group]

    direct[metadata[:, :, 1].any(axis=1)] = np.nan
    return partial.tobytes(), direct, metadata.tobytes()


def finish_reference(partials, metadata, shape, *, sentinel=b"\xa5"):
    """Return complete pitched FP32 output from independent segment partials."""
    import numpy as np

    m, n, groups, pitch = shape
    rows, slices, _ = geometry(m, groups)
    scratch, records, _ = finish_spans(shape)
    if len(partials) != scratch or len(metadata) != records or len(sentinel) != 1:
        raise ValueError("dense reference partial or metadata extent")
    block = np.frombuffer(partials, dtype="<f4").reshape(slices, rows, n)
    data = block[:, :m * 4].reshape(slices, m, 4, n)
    result = np.zeros((m, n), dtype="<f4")
    for token in range(m):
        states = [unpack_from("<iI", metadata, (token * slices + part) * 64) for part in range(slices)]
        if any(error or not -80 <= exponent <= 64 for exponent, error in states):
            continue
        for part, (exponent, _) in enumerate(states):
            hi, lo, fine = (arr.astype(np.float64) for arr in data[part, token, :3])
            pair = (np.ldexp(hi, exponent) + np.ldexp(lo, exponent - 7)).astype(np.float32)
            weighted = (pair + np.ldexp(fine, exponent - 14)).astype(np.float32)
            if part:
                result[token] += weighted
            else:
                result[token] = weighted
    return (sentinel * ((pitch - n) * 4)).join(row.tobytes() for row in result)
