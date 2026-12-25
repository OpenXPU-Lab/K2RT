# SPDX-License-Identifier: Apache-2.0
"""Standard-library Q4_0 N32 packing for the measurement host."""

from hashlib import sha256


_LOW = bytes((x & 15) ^ 8 for x in range(256))
_HIGH = bytes((x >> 4) ^ 8 for x in range(256))
_LOW_SHIFTED = bytes(x << 4 for x in _LOW)
_HIGH_SHIFTED = bytes(x << 4 for x in _HIGH)
_NONFINITE = bytes(int(x & 0x7C == 0x7C) for x in range(256))


def pack(weight, source):
    """Match compiler.lowbit.mlp35.pack using fixed 32-byte column gathers."""
    from .formats import Weight
    if type(weight) is not Weight or weight.format != "Q4_0" or weight.n % 32:
        raise ValueError("expected complete Q4_0 N32 panels")
    source = memoryview(source).cast("B")
    start = weight.offset
    stop = start + weight.nbytes
    if stop > len(source):
        raise ValueError("truncated GGUF tensor")
    identity = sha256()
    groups = weight.k // 32
    codes = bytearray(weight.n * groups * 16)
    scales = bytearray(weight.n * groups * 2)
    row_bytes = weight.row_bytes
    code_offset = scale_offset = 0
    for tile in range(start, stop, 32 * row_bytes):
        rows = bytes(source[tile:tile + 32 * row_bytes])
        identity.update(rows)
        for group in range(groups):
            block = group * 18
            low = rows[block::row_bytes]
            high = rows[block + 1::row_bytes]
            if b"\x01" in high.translate(_NONFINITE):
                raise ValueError("nonfinite GGUF Q4 scale")
            scales[scale_offset:scale_offset + 64:2] = low
            scales[scale_offset + 1:scale_offset + 64:2] = high
            scale_offset += 64
            for index in range(8):
                even = rows[block + 2 + 2 * index::row_bytes]
                odd = rows[block + 3 + 2 * index::row_bytes]
                lower = int.from_bytes(even.translate(_LOW), "little") | int.from_bytes(odd.translate(_LOW_SHIFTED), "little")
                upper = int.from_bytes(even.translate(_HIGH), "little") | int.from_bytes(odd.translate(_HIGH_SHIFTED), "little")
                pos = code_offset + index * 32
                codes[pos:pos + 32] = lower.to_bytes(32, "little")
                codes[pos + 256:pos + 288] = upper.to_bytes(32, "little")
            code_offset += 512
    if identity.hexdigest() != weight.sha256:
        raise ValueError("GGUF tensor identity")
    return bytes(codes), bytes(scales)
