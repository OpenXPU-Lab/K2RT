# SPDX-License-Identifier: Apache-2.0
"""Standalone MAIN46 community Q6_K reference for the GDN back projection."""

import numpy as np


def back(mid: bytes, w: bytes, scale: bytes) -> dict[str, bytes]:
    """Run the community K4096 N2048 A8, W8 and two-P128-chunk contract."""
    if len(mid) != 16384 or len(w) != 8388608 or len(scale) != 2097152:
        raise ValueError("incorrect extent for mid, W or S")

    x = np.frombuffer(mid, "<f4").reshape(16, 256)
    factors = np.frombuffer(scale, "<f4").reshape(64, 256, 32)
    if not np.isfinite(x).all() or not np.isfinite(factors).all():
        raise ValueError("mid and scales must be finite")

    peak = np.max(np.abs(x), axis=1)
    inverse = np.zeros(16, dtype="<f4")
    with np.errstate(over="ignore"):
        np.divide(np.float32(127), peak, out=inverse, where=peak > 0)
    if not np.isfinite(inverse).all():
        raise ValueError("activation peak requires an undefined community float-to-int conversion")
    gain = (peak / np.float32(127)).astype("<f4")
    scaled = x * inverse[:, None]
    offset = np.where(scaled >= 0, np.float32(0.5), np.float32(-0.5))
    digits = np.clip(np.trunc(scaled + offset), -127, 127).astype("i1").reshape(256, 16)
    panel = np.zeros((256, 32), dtype="i1")
    panel[:, :16] = digits
    q = np.broadcast_to(panel[:, None, :], (256, 32, 32)).tobytes()
    asc = np.repeat(gain, 16).astype("<f4")

    weights = np.frombuffer(w, "i1").reshape(64, 256, 16, 32).astype("i2")
    dots = (weights * digits[None, :, :, None].astype("i2")).sum(axis=2, dtype="i4")
    terms = (dots.astype("<f4") * asc[None, :, None]) * factors
    accumulator = terms[:, :128, :] + terms[:, 128:, :]
    for live in (64, 32, 16, 8, 4, 2, 1):
        accumulator[:, :live, :] += accumulator[:, live:2 * live, :]
    y = accumulator[:, 0, :].astype("<f4", copy=False)
    if not np.isfinite(y).all():
        raise ValueError("community reduction result is nonfinite")
    return {"q": q, "asc": asc.tobytes(), "y": y.tobytes()}
