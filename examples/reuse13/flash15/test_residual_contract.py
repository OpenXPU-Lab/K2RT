# SPDX-License-Identifier: Apache-2.0
"""Bounds and precision checks for W4/W8 paired activations."""

from math import ldexp
from struct import pack
import unittest

from compiler.v04.packed_residual15 import encode, tiles

from .residual_probe import probe


class PairedActivation(unittest.TestCase):
    def test_complete_pairs_for_odd_compact_sram_limit(self):
        m, k = 5, 288
        data = pack(f"<{m * k}f", *((i % 191 - 95) / 17 for i in range(m * k)))
        for mode in (16, 18):
            batches = tuple(tiles(data, m, k, mode))
            self.assertEqual([x.activations.m for x in batches], [6, 4])
            self.assertEqual([x.row_start for x in batches], [0, 3])
            self.assertTrue(all(len(x.activations.tiles) == 1 for x in batches))
        with self.assertRaisesRegex(ValueError, "too wide"):
            tuple(tiles(bytes(1056 * 4), 1, 1056, 18))

    def test_residual_and_ties(self):
        values = (127.5, 0.0, -0.0, -.625, .625, .5, -.5, 127.125)
        rows = encode(pack("<8f", *values), 1, 8)
        h, l, s = rows.main[0], rows.residual[0], rows.exponents[0]
        self.assertEqual(s, 1)
        self.assertEqual(h, (64, 0, 0, 0, 0, 0, 0, 64))
        self.assertEqual(tuple(ldexp(a + b / 128, s) for a, b in zip(h, l, strict=True)), values)
        with self.assertRaisesRegex(ValueError, "finite"):
            encode(pack("<f", float("nan")), 1, 1)

    def test_uncalibrated_early_flash_fixture(self):
        for mode, legacy in ((16, 39), (18, 38)):
            report = probe(mode, "early", 1e-7)["records"]
            self.assertEqual(report["a8"]["controlled_flash_delta"]["differing_words"], legacy)
            self.assertEqual(report["paired"]["controlled_flash_delta"]["differing_words"], 0)
            for row in report["paired"]["projections"]:
                self.assertLess(row["paired"]["relative_l2"], 0.0001)
                self.assertGreater(row["a8"]["relative_l2"], 0.008)


if __name__ == "__main__":
    unittest.main()
