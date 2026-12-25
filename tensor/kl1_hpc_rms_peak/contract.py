# SPDX-License-Identifier: Apache-2.0
"""Host references for certified peak selection and retained Stream16 bytes."""

from math import isfinite, ldexp
from pathlib import Path
from random import Random
from struct import pack_into, unpack_from

from tensor.kl1_hpc_rms import contract as rms


SHIFTS = (3, 4, 5)
EXTRA_REAL = ("prefill-0", "prefill-7", "prefill-16")
GENERATED = ("gen-safe", "gen-unsafe", "gen-boundary", "gen-rails")
CASES = (*rms.CASES, *EXTRA_REAL, *GENERATED)
NEGATIVE = ("gamma-nan", "input-nan", "overflow", "total-overflow", "gen-rails")
BOUND = 8


def source_digest():
    return rms.digest(Path(__file__).with_name("peak.xpu").read_bytes())


def fixture(directory, name):
    rms.require(name in CASES, "unknown RMS peak workload")
    if name in rms.CASES:
        return rms.fixture(directory, name)
    if name in EXTRA_REAL:
        prefill = (directory / "prefill.f32").read_bytes()
        rms.require(rms.digest(prefill) == rms.RAW_PINS["prefill"], "frozen prefill capture fingerprint")
        row = int(name.split("-")[1])
        offset = row * rms.ROW.size
        return prefill[offset:offset + rms.ROW.size], rms.fixture(directory, "decode")[1]

    rng = Random(1213)
    if name == "gen-boundary":
        inverse = rms.factor(float(rms.WIDTH))
        peak = rms.f32(127.5 / inverse)
        return rms.ROW.pack(*([1.0] * rms.WIDTH)), rms.ROW.pack(*([peak] + [1.0] * (rms.WIDTH - 1)))
    x = [rng.randrange(-1024, 1025) / 256 for _ in range(rms.WIDTH)]
    gamma = [rng.randrange(128, 2049) / 1024 for _ in range(rms.WIDTH)]
    if name == "gen-unsafe":
        x[1], gamma[3] = ldexp(1.0, -40), ldexp(1.0, -65)
    elif name == "gen-rails":
        gamma[1] = ldexp(1.0, 95)
    return rms.ROW.pack(*x), rms.ROW.pack(*gamma)


def value(bits):
    return rms.F32.unpack(rms.U32.pack(bits))[0]


def quant_power(bits):
    return (bits // (1 << 23) - 133 if bits else 0) + (bits % (1 << 23) >= 0x7f0000)


def manageable(y):
    bits = rms.word(y) & 0x7fffffff
    return bits == 0 or 95 <= bits >> 23 <= 159


def cert_p(peak, factor):
    if not 87 <= rms.word(factor) >> 23 <= 137:
        return None
    proxy = rms.word(rms.multiply(value(peak), factor))
    if proxy == 0:
        return 0 if peak == 0 else None
    if not 0x00800008 <= proxy <= 0x7f7ffff7:
        return None
    low, high = quant_power(proxy - BOUND), quant_power(proxy + BOUND)
    return low if low == high and -80 <= low <= 64 else None


def references(x, gamma):
    ordered, parallel, sums, fp64 = rms.calculate(x, gamma)
    values, weights = rms.ROW.unpack(x), rms.ROW.unpack(gamma)
    stats = bytearray(sums)
    for offset in range(0, rms.WIDTH, rms.TILE):
        start = offset // rms.TILE * 64
        pairs = tuple(zip(values[offset:offset + rms.TILE], weights[offset:offset + rms.TILE], strict=True))
        permitted = unpack_from("<I", sums, start + 4)[0] == 0 and all(manageable(a) and manageable(b) for a, b in pairs)
        peak = max(rms.word(rms.multiply(abs(a), abs(b))) for a, b in pairs) if permitted else 0
        pack_into("<II", stats, start + 8, peak, int(not permitted))
    total = 0.0
    for offset in range(0, len(sums), 64):
        partial, bad = unpack_from("<fI", sums, offset)
        total = rms.add(total, partial) if not bad else float("inf")
    states = []
    for first in (0, 4):
        records = [unpack_from("<II", stats, (first + i) * 64 + 8) for i in range(4)]
        exact = unpack_from("<iI", parallel.metadata, first // 4 * 64)
        power = None
        if isfinite(total) and not any(bad for _, bad in records):
            power = cert_p(max(peak for peak, _ in records), rms.factor(total))
        if power is not None:
            rms.require((power, 0) == exact, "certified shortcut power disagrees with original normalized peak")
        states.append("invalid-row" if not isfinite(total) else "certified" if power is not None else "fallback")
    return ordered, parallel, bytes(stats), tuple(states), fp64
