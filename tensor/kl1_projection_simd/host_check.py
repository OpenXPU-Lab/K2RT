"""Verify exact source arithmetic and emulated DMA spans without XRE."""
import ctypes as c
import json
import sys

import numpy as np

from .reference import operands, ordered, panel_weights, panel_x


def inputs(n, k, t, edge):
    rng = np.random.default_rng(2631 + n + k + t)
    weights = np.empty((n, k // 32, 34), dtype=np.uint8)
    if edge:
        half_words = np.array([0, 0x8000, 1, 0x8001, 0x3c00, 0x7bff, 0xfbff], dtype="<u2")
        scales = rng.choice(half_words, size=(n, k // 32)).astype("<u2")
        values = np.array([-0.0, 0.0, 2.0**-79, -2.0**-79, 2.0**89, -2.0**89, 0.25, -0.25], dtype="<f4")
        activation = rng.choice(values, size=(t, k)).astype("<f4")
    else:
        scales = rng.normal(size=(n, k // 32)).astype("<f2")
        activation = rng.normal(size=(t, k)).astype("<f4")
    weights[..., :2] = scales.view(np.uint8).reshape(n, k // 32, 2)
    weights[..., 2:] = rng.integers(0, 256, size=(n, k // 32, 32), dtype=np.uint8)
    return weights.tobytes(), activation.tobytes()


def verify(simd_path, raw_path):
    simd, raw = c.CDLL(simd_path), c.CDLL(raw_path)
    execute = simd.host_simd_projection
    signature = (c.c_void_p,) * 3 + (c.c_uint,) * 3
    execute.argtypes, execute.restype = (c.c_uint, *signature, c.POINTER(c.c_size_t)), None
    report = []
    for n, k, t, edge in ((64, 1024, 1, True), (64, 1024, 7, True), (64, 1024, 8, True),
                           (96, 3072, 1, False), (96, 6144, 9, True), (2048, 2048, 1, False),
                           (2048, 2048, 28, False)):
        w, x = inputs(n, k, t, edge)
        blocks, scales, values = operands(w, x, n, k, t)
        expected = ordered(blocks, scales, values)
        raw_func = raw.k2rt_v03_gemv_q8_full if t == 1 else raw.k2rt_v03_gemm_q8_full
        raw_func.argtypes, raw_func.restype = signature, None
        raw_output = c.create_string_buffer(len(expected))
        raw_func(w, x, raw_output, n, k, t)
        assert raw_output.raw == expected
        packed = panel_weights(w, n, k)
        for variant in (0,) if t == 1 else (1, 2):
            out = c.create_string_buffer(b"\xa5" * (len(expected) + 128), len(expected) + 128)
            reads = (c.c_size_t * 2)()
            execute(variant, packed, panel_x(values) if variant == 2 else x, c.byref(out, 64), n, k, t, reads)
            assert out.raw[:64] == out.raw[-64:] == b"\xa5" * 64 and out.raw[64:-64] == expected
            groups, tiles = n // 32, k // 128
            x_reads = min(groups, 64) if t == 1 and k <= 2048 else groups * tiles * (1 if t == 1 else 4 * (1 if variant == 2 else t))
            assert (reads[0], reads[1]) == (groups * tiles + x_reads, groups * t)
            report.append(dict(shape=[n, k, t], variant=variant, edge=edge, words=n*t,
                               read_requests=reads[0], write_requests=reads[1]))
    w, x = inputs(64, 1024, 1, False)
    for value in (2.0**-80, 2.0**90, np.inf, np.nan):
        bad = np.frombuffer(x, dtype="<f4").copy()
        bad[5] = value
        try:
            operands(w, bad.tobytes(), 64, 1024, 1)
        except ValueError:
            pass
        else:
            raise AssertionError("out-of-domain activation unexpectedly admitted")
    print(json.dumps(dict(passed=True, numerics="host ordered FP32 exact", cases=report)))


if __name__ == "__main__":
    verify(*sys.argv[1:])
