"""Check whether plain FP32 arithmetic preserves the staged two-code activation contract."""
import json
import math
import struct


def bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def word(value):
    return struct.unpack("<f", struct.pack("<I", value))[0]


def f32(value):
    return word(bits(value))


def ceil32(value):
    converted = bits(value)
    return word(converted + (word(converted) < value))


def nearest_away(value):
    fractional, integral = math.modf(abs(value))
    magnitude = int(integral) + (fractional >= 0.5)
    return -magnitude if value < 0 else magnitude


def mix(value):
    mask = 0xffffffff
    value = (value + 0x9e3779b9) & mask
    value = ((value ^ (value >> 16)) * 0x7feb352d) & mask
    value = ((value ^ (value >> 15)) * 0x846ca68b) & mask
    return value ^ (value >> 16)


def encode(values, cpu_contract):
    high_max = max(map(abs, values)) or 1.0
    if cpu_contract:
        step = high_max / 127
        high = [nearest_away(x / step) for x in values]
        residual = [x - q * step for x, q in zip(values, high, strict=True)]
        low_max = ceil32(max(map(abs, residual))) or 1.0
        low = [nearest_away(x / (low_max / 127)) for x in residual]
    else:
        step = f32(high_max / 127)
        high = [nearest_away(f32(x / step)) for x in values]
        residual = [f32(x - f32(q * step)) for x, q in zip(values, high, strict=True)]
        low_max = f32(max(map(abs, residual))) or 1.0
        low = [nearest_away(f32(x / f32(low_max / 127))) for x in residual]
    return (bits(high_max), bits(low_max)), high, low


def check(values):
    control, hp, lp = encode(values, cpu_contract=True)
    trial, ht, lt = encode(values, cpu_contract=False)
    result = dict(elements=len(values), cpu_scale_words=[f"{x:08x}" for x in control],
                  f32_scale_words=[f"{x:08x}" for x in trial])
    for kind, a, b in (("high", hp, ht), ("low", lp, lt)):
        wrong = [dict(index=i, input=values[i], cpu=expected, f32=actual)
                 for i, (expected, actual) in enumerate(zip(a, b, strict=True)) if expected != actual]
        result[kind + "_mismatches"] = len(wrong)
        result["first_" + kind + "_mismatch"] = wrong[0] if wrong else None
    return result


if __name__ == "__main__":
    results = {}
    for t in (1, 28):
        values = [((mix(i ^ 0xe2cb159e) & 2047) - 1024) / 1024 for i in range(t * 2048)]
        results[f"historical-fixture-t{t}"] = check(values)
    results["half-boundaries"] = check([1.0, *(f32((i+0.5)/127) for i in range(127))])
    print(json.dumps(results, indent=2))
