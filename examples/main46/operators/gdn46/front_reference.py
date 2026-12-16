# SPDX-License-Identifier: Apache-2.0
"""Independent CPU reference from GGUF bytes. Requires NumPy."""
import numpy as np


def _beta(x, raw):
    def expand(codes, weight=False):
        mag = codes & 0x7fff
        if np.any(mag > 0x4780) or (weight and np.any((mag != 0) & (mag < 0x2780))):
            raise ValueError("BF16 value outside the admitted envelope")
        return (codes.astype("<u4") << 16).view("<f4")

    bits = x.view("<u4")
    if np.any((bits & 0x7fffffff) >= 0x7f800000):
        raise ValueError("nonfinite activation")
    xr = expand((bits + 0x7fff + ((bits >> 16) & 1)) >> 16)
    w = expand(np.frombuffer(raw, "<u2").reshape(64, 2048), weight=True)
    acc = np.zeros((64, 32), "<f4")
    for start in range(0, 2048, 32):
        acc += w[:, start:start+32] * xr[start:start+32]
    for width in (16, 8, 4, 2, 1):
        acc = acc[:, :width] + acc[:, width:]
    return acc.tobytes()


def front(x: bytes, raw_q4k: bytes, raw_bf16: bytes) -> dict[str, bytes]:
    """Return the five front outputs, including physical Q8_K scratch."""
    if (len(x), len(raw_q4k), len(raw_bf16)) != (8192, 14155776, 262144):
        raise ValueError("expected K2048, N12288 and 64 beta/alpha rows")
    src = np.frombuffer(x, "<f4")
    if not np.isfinite(src).all():
        raise ValueError("nonfinite activation")
    ba = _beta(src, raw_bf16)
    rows = src.reshape(8, 256)
    peak = rows[np.arange(8), np.argmax(np.abs(rows), axis=1)]
    inv = np.zeros(8, "<f4")
    gain = np.zeros_like(inv)
    np.divide(np.float32(-127), peak, out=inv, where=peak != 0)
    np.divide(np.float32(1), inv, out=gain, where=inv != 0)
    if not np.isfinite(inv).all() or not np.isfinite(gain).all():
        raise ValueError("Q8_K scale overflow")
    q = np.rint(rows * inv[:, None]).astype("i1").reshape(8, 8, 32)
    sums = q.sum(axis=-1, dtype="<i4")
    blocks = np.frombuffer(raw_q4k, "u1").reshape(12288, 8, 144)
    factors = blocks[:, :, :4].copy().view("<f2").astype("<f4")
    if not np.isfinite(factors).all():
        raise ValueError("nonfinite Q4_K factors")
    result = np.zeros(12288, "<f4")
    for b in range(8):
        h = blocks[:, b, 4:16]
        a, m, mix = h[:, :4], h[:, 4:8], h[:, 8:12]
        sc = np.concatenate([a & 63, (mix & 15) | ((a >> 6) << 4)], axis=1)
        mn = np.concatenate([m & 63, (mix >> 4) | ((m >> 6) << 4)], axis=1)
        nibble = blocks[:, b, 16:].reshape(-1, 4, 32)
        u4 = np.stack((nibble & 15, nibble >> 4), axis=2).reshape(-1, 8, 32)
        dot = (u4.astype("<i2") * q[b]).sum(axis=2, dtype="<i4")
        # A four-group subtotal stays below 2^24. The EW tree incurs
        # at most one rounding, equivalent to the final int32 cast here.
        scaled = (dot * sc).sum(axis=1, dtype="<i4").astype("<f4")
        offset = (sums[b] * mn).sum(axis=1, dtype="<i4").astype("<f4")
        d, dm = (factors[:, b] * gain[b]).T
        result += d * scaled - dm * offset
    result[result == 0] = 0
    panel = np.zeros((144, 64), "i1")
    panel[:64, :32] = q.reshape(64, 32)
    repeated = np.repeat(sums.astype("<f4"), 32)
    return dict(q=panel.tobytes(), sums=repeated.tobytes(), gain=gain.tobytes()+bytes(32),
                qkvz=result.tobytes(), ba=ba)
