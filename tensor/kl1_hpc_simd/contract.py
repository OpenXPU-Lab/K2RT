# SPDX-License-Identifier: Apache-2.0
"""Numerical reuse of exact pack with independent peak and encode partitions."""

from hashlib import sha256
from pathlib import Path
from struct import pack_into, unpack_from

from tensor.kl1_hpc_exact.contract import pack_spans, packed_reference


WIDTH, GROUP, SLICES = 1024, 32, 32
STAGES = ("peak", "scalar", "simd")
EXACT = "f83abea1ad194fc010f0b7c1ecc2c29a7252c67e9fbf9c64ed078c16c6b0ed97"


def require(flag, message):
    if not flag:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def source_digest():
    return digest(Path(__file__).with_name("pack.xpu").read_bytes())


def spans(params):
    m, groups, peak_shift, pack_shift = params
    x, codes, meta = pack_spans((m, groups, pack_shift))
    pack_spans((m, groups, peak_shift))
    partials = (m * (groups // SLICES) * 64) << peak_shift
    return x, partials, codes, meta


def peaks(raw, params):
    x, partials, _, _ = spans(params)
    _, _, peak_shift, _ = params
    require(len(raw) == x, "FP32 sliced peak input extent")
    elements = WIDTH >> peak_shift
    result = bytearray(partials)
    for part in range(partials // 64):
        words = unpack_from(f"<{elements}I", raw, part * elements * 4)
        pack_into("<I", result, part * 64, max(word & 0x7fffffff for word in words))
    return bytes(result)


def reference(raw, params):
    m, groups, _, _ = params
    return peaks(raw, params), *packed_reference(raw, m, groups)
