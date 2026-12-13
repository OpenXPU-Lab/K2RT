# SPDX-License-Identifier: Apache-2.0
"""Tie neighbours, range rails and visible layout are exact integer contracts."""
from math import ldexp
from struct import pack, unpack
import unittest

from compiler.v04 import stream16
from tensor.kl1_hpc_four import contract as four

from .contract import biased, fixture, pack_spans, packed_reference, word, value


class TestPack(unittest.TestCase):
    def test_nearest_even_at_all_exponents(self):
        # x is already binary32. fp64 scalings with powers of two are exact.
        for p in range(-80, 65):
            for d, width in enumerate((127, 16319, 2088959)):
                for n in (0, 1, 2, 3, 62, 63, 64, 65, 126, width // 2, width - 1, width):
                    for sign in (1, -1):
                        middle = word(ldexp(sign * (n + .5), p - 7 * d))
                        for w in range(middle - 1, middle + 2):
                            x = value(w)
                            expected = tuple(round(ldexp(x, 7 * i - p)) for i in (0, 1, 2))
                            raw = (expected[0], expected[1] - 128 * expected[0],
                                   expected[2] - 128 * expected[1])
                            self.assertEqual(biased(x, p), tuple(x & 255 for x in raw))

    def test_rails(self):
        for p in (-80, -1, 0, 1, 64):
            for bits in (0, 1, 0x7fffff, 0x800000, 0x80000000, 0x80000001, 0x807fffff):
                self.assertEqual(biased(value(bits), p), (0, 0, 0))
            for sign in (-1, 1):
                x = ldexp(sign * 127.5, p)
                row = pack("<1024f", x, *([0.] * 1023))
                _, meta = packed_reference(row, 1, 32)
                self.assertEqual(unpack("<iI", meta[:8]), (p + 1, 0) if p < 64 else (0, 1))

    def test_old_layout(self):
        for m in (1, 4):
            for g in (32, 64, 96, 128, 160, 192):
                for label in ("ties", "rails", "invalid"):
                    row = fixture(label, m, g)
                    if m == 1 and label == "invalid":
                        with self.assertRaises(ValueError):
                            stream16.packed_reference(row, g)
                        _, size, meta = pack_spans((m, g, 0))
                        expected = bytes(size), (pack("<iI", 0, 1) + bytes(56)) * (meta // 64)
                    else:
                        expected = stream16.packed_reference(row, g) if m == 1 else four.packed_reference(row, m, g)
                    self.assertEqual(packed_reference(row, m, g), expected)
                    for shift in range(6):
                        if m * (g // 32) << shift <= 64:
                            self.assertEqual(pack_spans((m, g, shift)), (len(row), *map(len, expected)))
                        else:
                            with self.assertRaises(ValueError):
                                pack_spans((m, g, shift))

    def test_malformed(self):
        for args in ((1, 0, 0), (4, 33, 2), (4, 224, 0), (2, 32, 0), (True, 32, 0),
                     (1, 32, 6), (1, 32, -1), (1, 32, 1.), (4, 32, 5), (1, 32, True)):
            with self.assertRaises(ValueError):
                pack_spans(args)
        with self.assertRaises(ValueError):
            packed_reference(b"", 1, 32)
