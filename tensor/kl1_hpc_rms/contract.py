# SPDX-License-Identifier: Apache-2.0
"""Independent floating-point and Stream16 code references for a K2048 RMS row."""

from dataclasses import dataclass
from hashlib import sha256
from math import copysign, fsum, inf, isfinite, ldexp, sqrt
from pathlib import Path
from struct import Struct, pack_into, unpack_from


WIDTH, TILE, CHUNK, GROUP = 2048, 256, 1024, 32
ROWS = WIDTH // GROUP
STATS_BYTES, CODE_BYTES, META_BYTES = WIDTH // TILE * 64, (ROWS - 1) * 128 + 1024, WIDTH // CHUNK * 64
ROW = Struct("<2048f")
F32, U32 = Struct("<f"), Struct("<I")
EPSILON = F32.unpack(F32.pack(1e-6))[0]
RMS_PIN = "71437a28bb4aca4e495e2f5f865795ac78f760fc68c39d71126437b1900ab38e"
PACK_PIN = "ab449b62ad617ba55774ae3ca2431c134b2b0fd7a3488b0371cdeb3c9ba661ce"
RAW_PINS = {
    "gamma": "e6868cd3f22422b2a086fa075e4fbea47af3b0e0b950d03a6dbd78bd08b0e066",
    "decode": "ea5a38ea83088f996bd8590b3ccd9845d8a9263be458a7b759c686287f7c1fcb",
    "prefill": "464aae24574c7740b879130ad474e671e8ba450cf3485c31fa60a050dffb84a9",
}
CASES = ("decode", "holdout", "zero", "gamma-nan", "input-nan", "overflow", "total-overflow", "round-ties")
STAGES = ("partial", "encode")


@dataclass(frozen=True)
class Reference:
    normalized: bytes
    codes: bytes
    metadata: bytes


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(payload):
    return sha256(payload).hexdigest()


def source_digest():
    return digest(Path(__file__).with_name("rms_pack.xpu").read_bytes())


def f32(value):
    try:
        return F32.unpack(F32.pack(value))[0]
    except OverflowError:
        return copysign(inf, value)


def word(x):
    return U32.unpack(F32.pack(x))[0]


def native(x):
    """KL1 native scalar FP32 arithmetic flushes gradual underflow."""
    return copysign(0.0, x) if abs(x) < 2.0 ** -126 else x


def add(a, b):
    return native(f32(native(a) + native(b)))


def multiply(a, b):
    return native(f32(native(a) * native(b)))


def four_lanes(values):
    first = [0.0, 0.0, 0.0, 0.0]
    for index, value in enumerate(values):
        lane = index % 4
        first[lane] = add(first[lane], multiply(value, value))
    return add(add(first[0], first[1]), add(first[2], first[3]))


def factor(value):
    if not isfinite(value):
        return float("nan")
    average = add(multiply(value, 1.0 / WIDTH), EPSILON)
    inverse = F32.unpack(U32.pack(0x5f3759df - (word(average) >> 1)))[0]
    for _ in range(4):
        correction = add(1.5, -multiply(multiply(0.5, inverse), multiply(average, inverse)))
        inverse = multiply(inverse, correction)
    return inverse


def power_for(values):
    if not all(isfinite(v) for v in values):
        return None
    peak = max(word(v) & 0x7fffffff for v in values)
    power = (peak >> 23) - 133 if peak else 0
    power += (peak & 0x7fffff) >= 0x7f0000
    return power if -80 <= power <= 64 else None


def stream_reference(values):
    result, metadata = bytearray(CODE_BYTES), bytearray(META_BYTES)
    for start in range(0, WIDTH, CHUNK):
        tile = values[start:start + CHUNK]
        power = power_for(tile)
        at = start // CHUNK * 64
        if power is None:
            pack_into("<II", metadata, at, 0, 1)
            continue
        pack_into("<iI", metadata, at, power, 0)
        for row in range(0, CHUNK, GROUP):
            high = tuple(round(ldexp(x, -power)) for x in tile[row:row + GROUP])
            lows = tuple(round(ldexp(x, 7 - power)) - (h << 7)
                         for x, h in zip(tile[row:row + GROUP], high, strict=True))
            require(all(-127 <= n <= 127 for n in high) and all(-64 <= n <= 64 for n in lows), "paired digit overflow")
            pack_into("<64b", result, (start + row) // GROUP * 128, *high, *lows)
    return Reference(ROW.pack(*values), bytes(result), bytes(metadata))


def calculate(x, gamma):
    values, scales = ROW.unpack(x), ROW.unpack(gamma)
    stats = bytearray(STATS_BYTES)
    aggregate = 0.0
    for start in range(0, WIDTH, TILE):
        operands = values[start:start + TILE]
        block = four_lanes(operands) if all(isfinite(n) for n in operands) else inf
        valid = isfinite(block)
        pack_into("<fI", stats, start // TILE * 64, block if valid else 0.0, int(not valid))
        aggregate = add(aggregate, block)
    references = []
    for inverse in (factor(four_lanes(values)), factor(aggregate)):
        normalized = tuple(multiply(multiply(v, inverse), g) for v, g in zip(values, scales, strict=True))
        references.append(stream_reference(normalized))
    result = None
    if all(isfinite(v) for v in (*values, *scales)) and isfinite(aggregate):
        full = 1 / sqrt(fsum(v * v for v in values) / WIDTH + EPSILON)
        result = tuple(x * full * g for x, g in zip(values, scales, strict=True))
    return (*references, bytes(stats), result)


def decode(codes, meta):
    require(len(codes) == CODE_BYTES and len(meta) == META_BYTES, "Stream16 representation byte spans")
    output = []
    for row in range(ROWS):
        code_offset = row * 128
        scale_offset = (row * GROUP // CHUNK) * 64
        power, status = unpack_from("<iI", meta, scale_offset)
        require(status == 0 and -80 <= power <= 64, "Stream16 status")
        high_low = unpack_from("<64b", codes, code_offset)
        output.extend(ldexp(128 * h + l, power - 7) for h, l in zip(high_low[:32], high_low[32:], strict=True))
    return tuple(output)


def error(reference, actual):
    require(len(reference) == len(actual) == WIDTH, "norm reference length")
    delta = [abs(x - y) for x, y in zip(reference, actual, strict=True)]
    max_abs = max(delta)
    norm = sqrt(fsum(x * x for x in reference))
    return dict(max_abs=max_abs, relative_l2=sqrt(fsum(diff * diff for diff in delta)) / norm if norm else max_abs)


def fixture(directory, name):
    require(name in CASES, "unknown RMS workload")

    def read(stem):
        content = (directory / f"{stem}.f32").read_bytes()
        require(digest(content) == RAW_PINS[stem], f"RMS raw {stem} identity")
        return content

    gamma = read("gamma")
    if name == "holdout":
        parent = read("prefill")
        x = parent[27 * ROW.size:28 * ROW.size]
    else:
        x = read("decode")
    if name == "zero":
        x = (U32.pack(0) + U32.pack(0x80000000)) * (WIDTH // 2)
    elif name == "gamma-nan":
        gamma = U32.pack(0x7fc00000) + gamma[4:]
    elif name == "input-nan":
        x = U32.pack(0x7fc00000) + x[4:]
    elif name == "overflow":
        x = F32.pack(1e30) + x[4:]
    elif name == "total-overflow":
        x = F32.pack(2.0 ** 59) * WIDTH
    elif name == "round-ties":
        # Exactly representable targets in both scales with a wide enough peak to keep p=0.
        x = ROW.pack(*([1.0] * WIDTH))
        target = (127., -127., 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 1/256, -1/256, 3/256, -3/256)
        inverse = factor(float(WIDTH))
        gamma = ROW.pack(*(f32(target[i % len(target)] / inverse) for i in range(WIDTH)))
    require(len(x) == len(gamma) == ROW.size, "RMS fixture size")
    return x, gamma


def bias_negative_controls():
    probes = 0
    for power in (-80, -19, -1, 0, 28, 64):
        biases = [F32.unpack(U32.pack(((150 + power - 7 * digit) << 23) | 0x400000))[0]
                  for digit in range(2)]
        for fine in range(-32637, 32638):
            value = f32(ldexp(fine, power - 8))
            first = word(add(value, biases[0]))
            second = word(add(value, biases[1]))
            high = round(ldexp(value, -power))
            low = round(ldexp(value, 7 - power)) - (high << 7)
            require((first & 255, (second - (first << 7)) & 255) == (high & 255, low & 255), "floating bias tie or sign mismatch")
            probes += 1
    return probes
