"""Independently verify ordered FP32, byte-exact packing, and pitched DMA writes."""
import ctypes as c
import json
import sys

import numpy as np

from tensor.kl1_projection_simd.host_check import inputs
from tensor.kl1_projection_simd.reference import ordered, panel_weights


def pack_reference(raw, n, k, group, bfcode):
    source = np.frombuffer(raw, dtype="u1").reshape(n // group, group, k // 128, 4, 34)
    blocks = source.transpose(0, 2, 3, 1, 4)
    target = np.empty((n // group, k // 128, 4, group * (66 if bfcode else 34)), dtype="u1")
    scale_bytes = group * 2
    target[..., :scale_bytes] = blocks[..., :2].reshape(*target.shape[:-1], scale_bytes)
    quants = blocks[..., 2:].swapaxes(-1, -2)
    if bfcode:
        words = quants.view("i1").astype("<f4").view("<u4")
        assert np.all(words & 0xffff == 0)
        codes = np.ascontiguousarray(words >> 16, dtype="<u2")
        target[..., scale_bytes:] = codes.view("u1").reshape(*target.shape[:-1], group * 64)
        stored = target[..., scale_bytes:].copy().view("<u2").reshape(codes.shape)
        decoded = (stored.astype("<u4") << 16).view("<f4")
        assert np.array_equal(decoded, quants.view("i1"))
        quant_bytes = decoded.astype("i1").view("u1")
    else:
        target[..., scale_bytes:] = quants.reshape(*target.shape[:-1], group * 32)
        quant_bytes = target[..., scale_bytes:].reshape(*target.shape[:-1], 32, group)
    restored = np.empty_like(blocks)
    restored[..., :2] = target[..., :scale_bytes].reshape(*target.shape[:-1], group, 2)
    restored[..., 2:] = quant_bytes.swapaxes(-1, -2)
    assert restored.transpose(0, 3, 1, 2, 4).tobytes() == raw
    return target.tobytes()


def check(path, group, variant):
    native = c.CDLL(path)
    baseline = native.host_simd_v2_projection
    candidate = native.host_perf_projection
    baseline.argtypes, baseline.restype = (c.c_void_p,) * 3 + (c.c_uint,) * 4, None
    candidate.argtypes, candidate.restype = (*baseline.argtypes, c.POINTER(c.c_size_t)), None
    reports = []
    bfcode = variant in ("bfcode", "bf_il")
    if bfcode:
        codes = np.arange(-128, 128).astype("<f4")
        lower = (codes.view("<u4") >> 16 << 16).view("<f4")
        assert lower.tobytes() == codes.tobytes()
    cases = [
        (32, 128, 1, 64, "edge"), (96, 384, 2, 160, "edge"), (64, 256, 3, 128, "edge"),
        (96, 2048, 1, 128, "exception"), (96, 2048, 17, 160, "exception"),
        (32, 6272, 1, 96, "edge"), (96, 6272, 32, 192, "ordinary"),
        (2080, 256, 28, 2112, "ordinary"), (2048, 2048, 1, 2080, "ordinary"),
        (128, 256, 9, 160, "zeros"), (96, 768, 3, 96, "nan_inf"),
    ]
    if group == 16:
        cases.extend(((16, 128, 1, 48, "edge"), (48, 768, 31, 80, "exception"),
                      (1040, 256, 28, 1072, "ordinary")))
    for n, k, t, pitch, mode in cases:
        raw, x = inputs(n, k, t, mode == "edge")
        x = np.frombuffer(x, dtype="<f4").copy().reshape(t, k)
        if mode == "exception":
            x[-1, 523] = np.float32(2.0 ** -130)
            x[-1, 524] = np.float32(-(2.0 ** 100))
        if mode == "zeros":
            x[:, ::2], x[:, 1::2] = np.float32(0.0), np.float32(-0.0)
        if mode == "nan_inf":
            x[0, k // 2] = np.float32(np.inf)
            x[1, k // 2] = np.float32(np.nan)
        guard = b"\xa5" * 64
        size = ((t - 1) * pitch + n) * 4
        initial = guard + b"\x5a" * size + guard
        output = c.create_string_buffer(initial, len(initial))
        output_base = c.create_string_buffer(initial, len(initial))
        counts = (c.c_size_t * 2)()
        candidate(pack_reference(raw, n, k, group, bfcode), x.tobytes(), c.byref(output, 64),
                  n, k, t, pitch, counts)
        baseline_comparable = n % 32 == 0 and pitch % 32 == 0
        if baseline_comparable:
            baseline(panel_weights(raw, n, k), x.tobytes(), c.byref(output_base, 64), n, k, t, pitch)
            assert output.raw == output_base.raw, (n, k, t, pitch, mode, "baseline")
        blocks = np.frombuffer(raw, dtype="u1").reshape(n, k // 32, 34)
        scales = np.frombuffer(blocks[..., :2].tobytes(), dtype="<f2").reshape(n, k // 32).astype(np.float32)
        with np.errstate(invalid="ignore"):
            expected = np.frombuffer(ordered(blocks, scales, x), dtype="<f4").reshape(t, n)
        for i, row in enumerate(expected):
            begin = 64 + 4 * i * pitch
            actual = np.frombuffer(output.raw[begin:begin + 4*n], dtype="<f4")
            assert np.array_equal(np.isnan(actual), np.isnan(row))
            compare = ~np.isnan(row)
            assert actual[compare].tobytes() == row[compare].tobytes(), (n, k, t, pitch, mode, i)
            if i + 1 < t:
                assert output.raw[begin + 4*n:begin + 4*pitch] == b"\x5a" * (4 * (pitch - n))
        assert output.raw[:64] == output.raw[-64:] == guard
        groups, tiles = n // group, k // 128
        x_reads = min(64, groups) if t == 1 and k <= 2048 else groups * tiles * (1 if t == 1 else 4 * t)
        assert tuple(counts) == (groups * tiles * (2 if bfcode else 1) + x_reads, groups * t)
        reports.append(dict(shape=[n, k, t], output_pitch=pitch, mode=mode, words=n*t,
                            read_requests=counts[0], write_requests=counts[1], compared_v2=baseline_comparable))
    print(json.dumps(dict(passed=True, device_execution=False, variant=variant or "compact",
                          output_group=group, cases=reports)))


if __name__ == "__main__":
    check(sys.argv[1], int(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else "")
