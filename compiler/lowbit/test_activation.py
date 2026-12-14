# SPDX-License-Identifier: Apache-2.0
"""Host-only checks using synthetic binary32 words."""

from dataclasses import FrozenInstanceError
from struct import pack
import unittest

from compiler.lowbit.activation import ActivationRange


def words(*values):
    return pack(f"<{len(values)}I", *values)


class ActivationRangeTests(unittest.TestCase):
    def test_detects_words_outside_a_closed_domain(self):
        lower = 0x2B800000
        upper = 0x5F800000
        domain = ActivationRange(lower, upper)
        boundary_words = words(lower | 0x80000000, upper)
        self.assertTrue(domain.covers(ActivationRange.from_f32le(boundary_words)))
        below = ActivationRange.from_f32le(words(0x2A26FB9C, upper))
        above = ActivationRange.from_f32le(words(lower, (upper + 1) | 0x80000000))
        self.assertEqual(below.min_nonzero, 0x2A26FB9C)
        self.assertEqual(above.max_abs, 0x5F800001)
        self.assertFalse(domain.covers(below))
        self.assertFalse(domain.covers(above))

    def test_keeps_subnormal_and_finite_boundaries(self):
        scanned = ActivationRange.from_f32le(words(0x807FFFFF, 0x00800000, 0x80000001, 0xFF7FFFFF))
        self.assertEqual(scanned, ActivationRange(1, 0x7F7FFFFF, False))
        first_normal = ActivationRange(0x00800000, 0x7F7FFFFF)
        self.assertTrue(first_normal.covers(ActivationRange.from_f32le(words(0x80800000))))
        self.assertFalse(first_normal.covers(ActivationRange.from_f32le(words(0x007FFFFF))))

    def test_tracks_zero_independently_of_nonzero_magnitudes(self):
        zeros = ActivationRange(0, 0)
        without_zero = ActivationRange(1, 0x7F7FFFFF, False)
        with_zero = ActivationRange(1, 0x7F7FFFFF, True)
        for inputs in (words(0), words(0x80000000), words(0, 0x80000000)):
            self.assertEqual(ActivationRange.from_f32le(inputs), zeros)
        self.assertEqual(ActivationRange.from_f32le(words(1, 0xFF7FFFFF)), without_zero)
        self.assertEqual(ActivationRange.from_f32le(words(1, 0x80000000, 0xFF7FFFFF)), with_zero)
        self.assertTrue(zeros.covers(zeros))
        self.assertTrue(with_zero.covers(zeros))
        self.assertTrue(with_zero.covers(without_zero))
        self.assertFalse(without_zero.covers(zeros))
        self.assertFalse(without_zero.covers(with_zero))
        self.assertFalse(zeros.covers(without_zero))

    def test_rejects_nonfinite_and_incomplete_words(self):
        for invalid in (0x7F800000, 0xFF800000, 0x7F800001, 0xFFC00000):
            with self.subTest(word=invalid), self.assertRaisesRegex(ValueError, "finite"):
                ActivationRange.from_f32le(words(1, invalid))
        for invalid in (b"", b"\0", words(1) + b"\0\0", bytearray(words(1)), memoryview(words(1))):
            with self.subTest(data=invalid), self.assertRaisesRegex(ValueError, "complete"):
                ActivationRange.from_f32le(invalid)

    def test_rejects_invalid_domain_and_preserves_identity(self):
        for bounds in ((0, 0, False), (0, 1, True), (2, 1, True), (-1, 1, True),
                       (1, 0x7F800000, False), (True, 1, True), (1, 1, 1), (1, 0x80000000, True)):
            with self.subTest(bounds=bounds), self.assertRaises(ValueError):
                ActivationRange(*bounds)
        domain = ActivationRange(1, 1, False)
        with self.assertRaises(FrozenInstanceError):
            domain.zero = True
        with self.assertRaises(TypeError):
            domain.covers((1, 1, False))


if __name__ == "__main__":
    unittest.main()
