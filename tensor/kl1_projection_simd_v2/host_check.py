"""Replay the conditional fallback and pitched output after native lowering."""
import ctypes as c
import json
import sys

import numpy as np

from compiler.v04.commands import Launch, Operation, View, lower
from compiler.v04.q8_simd_v2 import FEATURES, KERNELS, PANEL, eligible, specialize_projection, validate_panel_scales
from tensor.kl1_projection_simd.host_check import inputs
from tensor.kl1_projection_simd.reference import ordered, panel_weights


def check(path):
    native = c.CDLL(path)
    call = native.host_simd_v2_projection
    call.argtypes, call.restype = (c.c_void_p,) * 3 + (c.c_uint,) * 4, None
    cases = []
    for n, k, t, budget, fallback in ((96, 128, 3, 32*128*2, False), (96, 2048, 1, 32*2048, True),
                                      (96, 2048, 34, 32*2048*33, True), (96, 6272, 37, 64*6272*17, False)):
        w, x = inputs(n, k, t, False)
        x = np.frombuffer(x, dtype="<f4").copy().reshape(t, k)
        if fallback:
            # Force the switch after an SIMD prefix and retain a nonzero subnormal term.
            x[:, 523] = 2.0 ** -130
            x[:, 524] = -2.0 ** 100
        blocks = np.frombuffer(w, dtype=np.uint8).reshape(n, k // 32, 34)
        scales = np.frombuffer(blocks[..., :2].copy().tobytes(), dtype="<f2").reshape(n, k // 32).astype(np.float32)
        expected = ordered(blocks, scales, x)
        weight = panel_weights(w, n, k)
        validate_panel_scales(weight)
        weight_stage = c.create_string_buffer(weight)
        act_stage = c.create_string_buffer(x.tobytes())
        guard = b"\xa5" * 64
        out_bytes = guard + b"\x5a" * len(expected) + guard
        out = c.create_string_buffer(out_bytes, len(out_bytes))
        dimensions = {(0, 0): len(w), (0, 1): k * t * 4, (0, 2): len(out_bytes)}
        views = View(0, 0, 0, len(w)), View(0, 1, 0, k*t*4), View(0, 2, 64, len(expected))
        tiled = specialize_projection(Operation(0, PANEL, (*views, n, k, t)), budget)
        lowered = lower(tiled, KERNELS, dimensions, {0: FEATURES})
        written = set()
        for item in lowered:
            if not isinstance(item, Launch):
                continue
            w_view, x_view, y_view, nt, kt, tt, pitch = item.arguments
            assert nt * kt * tt <= budget
            indexes = {(y_view.offset - 64) // 4 + i * pitch + j for i in range(tt) for j in range(nt)}
            assert not written.intersection(indexes)
            written.update(indexes)
            call(c.byref(weight_stage, w_view.offset), c.byref(act_stage, x_view.offset), c.byref(out, y_view.offset),
                 nt, kt, tt, pitch)
        assert len(written) == n*t and out.raw == guard + expected + guard
        cases.append(dict(shape=[n, k, t], launches=len(tiled), forced_fallback=fallback, words=n*t))
    assert not eligible(96, 128, 3, 4095) and not eligible(2**30, 128, 1, 2**60)
    assert not eligible(96, 130, 3, 2**20) and not eligible(97, 128, 3, 2**20)
    try:
        validate_panel_scales(b"\x00\x7c" + b"\0" * 32)
    except ValueError:
        pass
    else:
        raise AssertionError("non-finite weight scale admitted")
    print(json.dumps(dict(passed=True, device_execution=False, cases=cases)))


if __name__ == "__main__":
    check(sys.argv[1])
