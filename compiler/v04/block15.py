# SPDX-License-Identifier: Apache-2.0
"""Signed K32 weights with FP16 scales, FP32 activations and ordered FP32 output."""
from dataclasses import replace

from . import q8_lanes, q8_simd_v2
from .commands import Signature


def spans(args, decode):
    w, x, y = q8_simd_v2.variant_spans(args, decode)
    return w // 34 * 18, x, y


class Signed4:
    LAYOUT = "group32-tile128-block4-col32-row32-s4"
    SCHEMA = q8_lanes.SCHEMA
    PANEL = Signature("project", ("s4_f16", "f32", "f32"), (LAYOUT, "row-major", "row-major"))
    bfcode = False
    KERNELS = tuple(replace(op, symbol="k2rt_perf_s4_" + phase,
                            signature=Signature("project_s4_" + phase, ("s4_f16", "f32", "f32"),
                                                ("group32-tile128-block4-col32-row32-s4", "row-major", "row-major")),
                            pointer_spans=lambda a, decode=(phase == "decode"): spans(a, decode))
                    for op, phase in zip(q8_simd_v2.KERNELS, ("decode", "prefill"), strict=True))


def panel(scales, codes, *, wide=False):
    """Pack [group,32 columns,4 blocks,32 codes] without changing scale bits."""
    import numpy as np

    if (codes.dtype != np.int8 or codes.shape != (len(codes), 32, 4, 32) or len(codes) == 0
            or scales.shape != codes.shape[:-1] or scales.dtype != np.dtype("<f2")
            or not np.isfinite(scales).all() or codes.min() < -8 or codes.max() > 7):
        raise ValueError("signed nibble panel geometry, scale or range")
    y = codes.transpose(0, 2, 3, 1)
    if wide:
        raw = y.view("u1")
    else:
        raw = (y[..., ::2].view("u1") & 15) | (y[..., 1::2].view("u1") << 4)
    out = np.empty((len(y), 4, 32 * (34 if wide else 18)), dtype="u1")
    out[:, :, :64].view("<f2")[:] = scales.transpose(0, 2, 1)
    out[:, :, 64:] = raw.reshape(len(y), 4, -1)
    return out.tobytes()


def from_q4_0(raw, *, wide=False):
    """Transcode GGML tile order [groups,32 outputs,4 blocks,18] losslessly."""
    import numpy as np

    x = np.frombuffer(raw, dtype="u1").reshape(-1, 32, 4, 18)
    scales = x[..., :2].view("<f2")[..., 0]
    q = x[..., 2:]
    return panel(scales, np.concatenate((q & 15, q >> 4), axis=-1).astype("i1") - 8, wide=wide)


def requantize_q8_0(data, *, wide=False):
    """Explicitly lossy Q8_0 to S4 conversion. Ties use the first signed maximum."""
    import numpy as np

    x = np.frombuffer(data, dtype="u1").reshape(-1, 32, 4, 34)
    factors = x[..., :2].view("<f2")[..., 0].astype("<f4")
    codes = x[..., 2:].view("i1").astype("<f4")
    peak = np.take_along_axis(codes, np.abs(codes).argmax(-1)[..., None], axis=-1)
    step = peak * (-1.0 / 8)
    q = np.rint(codes / np.where(step == 0, 1, step)).clip(-8, 7).astype("i1")
    return panel((factors * step[..., 0]).astype("<f2"), q, wide=wide)
