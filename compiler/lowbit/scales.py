# SPDX-License-Identifier: Apache-2.0
"""Scan magnitude bounds for the stored binary16 fields of GGUF weights."""

from collections.abc import Iterable
from dataclasses import dataclass
from hashlib import sha256
from struct import Struct

from .formats import FORMATS, Weight


_FP16 = Struct("<H")
_MAGNITUDE = 0x7FFF
_MAX_FINITE = 0x7BFF


def _scale_offsets(format_name: str) -> tuple[int, ...]:
    if type(format_name) is not str or format_name not in FORMATS:
        raise ValueError("scale limits require a known GGUF format")
    return tuple(field.byte_offset for field in FORMATS[format_name].fields if field.encoding == "fp16")


def validate_limits(format_name: str, limits: tuple[int, ...]) -> None:
    """Validate one unsigned finite binary16 magnitude per stored scale field."""
    offsets = _scale_offsets(format_name)
    if (type(limits) is not tuple or not limits or len(limits) != len(offsets)
            or any(type(value) is not int or not 0 <= value <= _MAX_FINITE for value in limits)):
        raise ValueError("one finite binary16 magnitude is required per scale field")


def _update_maxima(data, block_start, offsets, maxima):
    for index, offset in enumerate(offsets):
        word, = _FP16.unpack_from(data, block_start + offset)
        magnitude = word & _MAGNITUDE
        if magnitude > _MAX_FINITE:
            raise ValueError("nonfinite binary16 scale in weight")
        if magnitude > maxima[index]:
            maxima[index] = magnitude


@dataclass(frozen=True)
class ScaleBounds:
    """Per-field maximum magnitudes bound to one complete weight descriptor."""

    weight: Weight
    maxima: tuple[int, ...]

    def __post_init__(self):
        if not isinstance(self.weight, Weight):
            raise ValueError("scale bounds require a weight descriptor")
        validate_limits(self.weight.format, self.maxima)

    @classmethod
    def scan(cls, weight: Weight, chunks: Iterable[bytes]) -> "ScaleBounds":
        """Scan the tensor payload in source order and verify its length and SHA-256.

        Each chunk may end anywhere within a block. The scanner carries at most
        one partial block between chunks.
        """
        if not isinstance(weight, Weight) or not isinstance(chunks, Iterable):
            raise ValueError("weight descriptor and iterable of bytes required")
        offsets = _scale_offsets(weight.format)
        maxima = [0] * len(offsets)
        width = weight.layout.block_bytes
        expected = weight.nbytes
        checksum = sha256()
        total = 0
        pending = b""
        for chunk in chunks:
            if type(chunk) is not bytes:
                raise ValueError("weight chunks must be bytes")
            total += len(chunk)
            if total > expected:
                raise ValueError("weight payload length exceeds descriptor")
            checksum.update(chunk)
            start = 0
            if pending:
                start = width - len(pending)
                if len(chunk) < start:
                    pending += chunk
                    continue
                _update_maxima(pending + chunk[:start], 0, offsets, maxima)
            end = start + ((len(chunk) - start) // width) * width
            for block_start in range(start, end, width):
                _update_maxima(chunk, block_start, offsets, maxima)
            pending = chunk[end:]
        if total != expected:
            raise ValueError("weight payload length differs from descriptor")
        if checksum.hexdigest() != weight.sha256:
            raise ValueError("weight payload SHA-256 differs from descriptor")
        return cls(weight, tuple(maxima))

    def covers(self, weight: Weight, limits: tuple[int, ...]) -> bool:
        """Check the complete descriptor and each corresponding scale limit."""
        if not isinstance(weight, Weight) or weight != self.weight:
            return False
        validate_limits(weight.format, limits)
        return all(maximum <= limit for maximum, limit in zip(self.maxima, limits, strict=True))
