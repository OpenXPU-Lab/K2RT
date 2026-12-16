"""Standard-library host oracle for the MAIN46 Q5_K W8 M1 chain.

x is little-endian FP32, w is unsigned W8[tile, group, k32, n32],
and h contains the unchanged Q5_K headers in row-major block order.
"""
from array import array
import math
import struct
import sys

_SHAPES = {(2048, 12288), (4096, 2048)}
_F32 = struct.Struct("<f")
_HEADER_HALF = struct.Struct("<ee")
_LANE_BIAS = 1 << 17
_PACKED_BIAS = int.from_bytes(_LANE_BIAS.to_bytes(3, "little") * 32, "little")


def _f32(value):
    return _F32.unpack(_F32.pack(value))[0]


def _encode(x, k):
    digits, gains = [], []
    for start in range(0, 4 * k, 1024):
        values = struct.unpack_from("<256f", x, start)
        peak = max(values, key=abs)
        if not all(map(math.isfinite, values)):
            raise ValueError("nonfinite FP32 activation")
        try:
            inverse = _f32(-127.0 / peak) if peak else 0.0
        except OverflowError:
            inverse = math.inf
        if not math.isfinite(inverse):
            gains.append(math.nan)
            digits.extend((0,) * 256)
        else:
            gains.append(_f32(1.0 / inverse) if inverse else 0.0)
            digits.extend(min(127, round(_f32(value * inverse))) for value in values)
    groups = [digits[i:i + 32] for i in range(0, k, 32)]
    q = b"".join(struct.pack("32b", *group) * 32 for group in groups)
    sums = [sum(group) for group in groups]
    aux = struct.pack(f"<{len(gains)}f{len(sums)}i", *gains, *sums)
    return q, aux.ljust((len(aux) + 63) & ~63, b"\0"), groups, gains, sums


def _partial(w, groups, n):
    # Each 24-bit lane is biased above the largest possible negative dot.
    # Signed scalar products can then accumulate across all 32 lanes without carries.
    wide = bytearray(96)
    output = array("f")
    append = output.append
    from_bytes = int.from_bytes
    for tile in range(n // 32):
        cursor = tile * len(groups) * 1024
        for group in groups:
            packed = _PACKED_BIAS
            for index, value in enumerate(group):
                if value:
                    begin = cursor + index * 32
                    wide[::3] = w[begin:begin + 32]
                    packed += value * from_bytes(wide, "little")
            lanes = packed.to_bytes(96, "little")
            for lane in range(0, 96, 3):
                append((lanes[lane] | (lanes[lane + 1] << 8) | (lanes[lane + 2] << 16)) - _LANE_BIAS)
            cursor += 1024
    return output


def _fold(p, h, gains, sums, n):
    blocks = len(gains)
    y = array("f")
    for row in range(n):
        first_p = (row // 32) * blocks * 256 + row % 32
        first_h = row * blocks * 16
        value = 0.0
        for block, gain in enumerate(gains):
            idx = first_h + block * 16
            d, dmin = _HEADER_HALF.unpack_from(h, idx)
            offset = first_p + block * 256
            group = block * 8
            dot = correction = 0
            for g in range(4):
                sc = h[idx + 4 + g]
                mn = h[idx + 8 + g]
                both = h[idx + 12 + g]
                dot += (sc & 63) * int(p[offset + g * 32])
                dot += ((both & 15) | ((sc >> 6) << 4)) * int(p[offset + (g + 4) * 32])
                correction += (mn & 63) * sums[group + g]
                correction += ((both >> 4) | ((mn >> 6) << 4)) * sums[group + g + 4]
            left = _f32(_f32(d * gain) * _f32(dot))
            right = _f32(_f32(dmin * gain) * _f32(correction))
            value = _f32(value + _f32(left - right))
        y.append(value if value else 0.0)
    return y


def project(x: bytes, w: bytes, h: bytes, k: int, n: int) -> dict:
    """Return the exact q, aux, p and y buffers for a supported M1 shape."""
    if (k, n) not in _SHAPES:
        raise ValueError("unsupported Q5_K W8 shape")
    if (len(x), len(w), len(h)) != (k * 4, k * n, n * (k // 256) * 16):
        raise ValueError("invalid Q5_K W8 buffer extent")
    if max(w) > 31:
        raise ValueError("invalid unsigned Q5_K code")
    q, aux, groups, gains, sums = _encode(x, k)
    p = _partial(w, groups, n)
    y = _fold(p, h, gains, sums, n)
    if sys.byteorder != "little":
        p.byteswap()
        y.byteswap()
    return dict(q=q, aux=aux, p=p.tobytes(), y=y.tobytes())
