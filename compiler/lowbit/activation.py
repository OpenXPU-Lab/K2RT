# SPDX-License-Identifier: Apache-2.0
"""Signed binary32 activation domains described by finite magnitude words."""

from dataclasses import dataclass
from struct import iter_unpack


_MAGNITUDE_MASK = 0x7FFFFFFF
_MAX_FINITE = 0x7F7FFFFF


@dataclass(frozen=True)
class ActivationRange:
    """A closed range of nonzero magnitudes with optional signed zeros.

    The bounds are unsigned binary32 magnitude words. They apply equally to
    positive and negative inputs. The all-zero domain has two zero bounds.
    """

    min_nonzero: int
    max_abs: int
    zero: bool = True

    def __post_init__(self) -> None:
        if (type(self.min_nonzero) is not int or type(self.max_abs) is not int
                or type(self.zero) is not bool
                or not 0 <= self.min_nonzero <= self.max_abs <= _MAX_FINITE):
            raise ValueError("activation bounds must be ordered finite binary32 magnitude words")
        if self.min_nonzero == 0 and (self.max_abs != 0 or not self.zero):
            raise ValueError("zero bounds must describe the all-zero activation domain")

    @classmethod
    def from_f32le(cls, data: bytes) -> "ActivationRange":
        """Scan a nonempty stream of little-endian binary32 words."""
        if type(data) is not bytes or not data or len(data) % 4:
            raise ValueError("activation data must contain complete binary32 words")
        minimum = _MAX_FINITE
        maximum = 0
        zero = False
        for word, in iter_unpack("<I", data):
            magnitude = word & _MAGNITUDE_MASK
            if magnitude > _MAX_FINITE:
                raise ValueError("activation data must be finite")
            if magnitude == 0:
                zero = True
                continue
            minimum = min(minimum, magnitude)
            maximum = max(maximum, magnitude)
        return cls(minimum if maximum else 0, maximum, zero)

    def covers(self, other: "ActivationRange") -> bool:
        """Check whether this domain includes all magnitudes and zeros in other."""
        if not isinstance(other, ActivationRange):
            raise TypeError("expected an activation range")
        return (self.zero or not other.zero) and (
            other.max_abs == 0
            or self.min_nonzero <= other.min_nonzero and other.max_abs <= self.max_abs
        )
