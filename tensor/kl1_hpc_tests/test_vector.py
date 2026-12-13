# SPDX-License-Identifier: Apache-2.0
"""Public CPU checks for synthetic KL1 attention and RMS encoding contracts."""

from struct import pack_into, unpack_from
import unittest

from tensor.kl1_hpc_rms import contract as rms
from tensor.kl1_hpc_split import contract as split
from tensor.kl1_hpc_split128 import contract as wide
from tensor.kl1_hpc_split128_many import contract as many


class SplitTests(unittest.TestCase):
    def test_page_ranges_cover_once_and_retain_tail(self):
        for visible, shift, pages in ((0, 4, 0), (17, 1, 2), (4099, 4, 257), (16381, 4, 1024)):
            with self.subTest(visible=visible, shift=shift):
                partitions = split.splits_for(shift)
                ranges = [split.page_range(visible, part, partitions) for part in range(partitions)]
                self.assertEqual([page for chunk in ranges for page in chunk], list(range(pages)))
                self.assertLessEqual(max(map(len, ranges)) - min(map(len, ranges)), 1)
        for invalid in (-1, 5, True, 1.0):
            with self.assertRaises(ValueError):
                split.splits_for(invalid)

    def test_d32_masked_rows_and_independent_scratch_checks(self):
        case, inputs, expected = split.fixture("smoke")
        self.assertEqual(split.compare_full(case, expected, expected)["max_relative_l2"], 0.0)
        shift = 1
        scratch = bytearray(split.scratch_span(case.shape, shift))
        first = split.SLOTS * 2 * split.STATE.size
        for offset in (first, first + split.STATE.size):
            pack_into("<fI", scratch, offset + 33 * 4, 1.0, split.LIVE)
        self.assertEqual(split.inspect_scratch(case, shift, inputs, scratch), dict(empty=14, live=2, invalid=0))
        for offset in (first + 35 * 4, first + 34 * 4, 0):
            bad = bytearray(scratch)
            bad[offset] ^= 1
            with self.assertRaises(ValueError):
                split.inspect_scratch(case, shift, inputs, bad)
        with self.assertRaises(ValueError):
            split.compare_full(case, expected, expected[1:])


class WideTests(unittest.TestCase):
    def test_d128_tail_and_poison_preserve_exact_mask_contract(self):
        for name, invalid in (("diag", 0), ("poison", 3), ("bad-page", 4), ("bad-length", 4)):
            with self.subTest(name=name):
                shape, lengths, inputs, y = wide.fixture(name)
                self.assertEqual(lengths, (0, 16, 35))
                checks = wide.compare(shape, wide.oracle(shape, inputs), y)
                self.assertEqual((checks["masked_heads"], checks["invalid_heads"], checks["max_abs"]), (4, invalid, 0.0))
                with self.assertRaises(ValueError):
                    wide.compare(shape, y, bytes((1,)) + y[1:])
        with self.assertRaises(ValueError):
            wide.Shape(1, 4, 3, 17, 2, 1)

    def test_many_compact_single_head_and_last_page(self):
        shape = wide.Shape(1, 1, 1, 17, 2, 1)
        q = wide.ZERO + wide.POISON * 3
        k = v = bytes(shape.spans[1])
        inputs = (q, k, v, wide.metadata(shape, (17,), (1, 0)))
        span = many.scratch_span(shape, 6)
        self.assertEqual(span, 64 * wide.STATE.size)
        scratch = bytearray(span)
        for job in (31, 63):
            pack_into("<fI", scratch, job * wide.STATE.size + 129 * 4, 1.0, 1)
        self.assertEqual(many.inspect_scratch(shape, 6, inputs, scratch), dict(empty=62, live=2, invalid=0))
        self.assertEqual(wide.oracle(shape, inputs), wide.ZERO * 4)
        with self.assertRaises(ValueError):
            many.inspect_scratch(shape, 6, inputs, scratch[:-1])
        with self.assertRaises(ValueError):
            many.scratch_span(wide.Shape(1, 2, 1, 17, 2, 1), 6)
        with self.assertRaises(ValueError):
            many.splits_for(2)


class RmsTests(unittest.TestCase):
    def test_two_digits_half_ties_and_slice_status(self):
        values = [0.0] * rms.WIDTH
        values[:9] = (127.0, 0.5, -0.5, 1.5, -1.5, 1 / 256, -1 / 256, 3 / 256, -3 / 256)
        values[rms.CHUNK] = float("nan")
        encoded = rms.stream_reference(values)
        self.assertEqual(unpack_from("<iI", encoded.metadata, 0), (0, 0))
        self.assertEqual(unpack_from("<iI", encoded.metadata, 64), (0, 1))
        self.assertEqual(unpack_from("<9b", encoded.codes, 0), (127, 0, 0, 2, -2, 0, 0, 0, 0))
        self.assertEqual(unpack_from("<9b", encoded.codes, 32), (0, 64, -64, -64, 64, 0, 0, 2, -2))
        self.assertEqual(encoded.codes[rms.CHUNK // rms.GROUP * 128:], bytes(rms.CODE_BYTES - 4096))
        with self.assertRaises(ValueError):
            rms.decode(encoded.codes, encoded.metadata)

    def test_norm_unit_row_and_all_row_overflow(self):
        gamma = rms.ROW.pack(*([1.0] * rms.WIDTH))
        old, partial, records, fp64 = rms.calculate(gamma, gamma)
        self.assertEqual(old.codes, partial.codes)
        self.assertEqual(old.metadata, partial.metadata)
        self.assertEqual(unpack_from("<fI", records, 0), (256.0, 0))
        self.assertLess(rms.error(fp64, rms.decode(partial.codes, partial.metadata))["relative_l2"], 0.001)
        large = rms.ROW.pack(*([2.0 ** 59] * rms.WIDTH))
        _, partial, records, fp64 = rms.calculate(large, gamma)
        self.assertIsNone(fp64)
        self.assertEqual(unpack_from("<fI", records, 0), (2.0 ** 126, 0))
        self.assertEqual(unpack_from("<iI", partial.metadata, 0), (0, 1))
        self.assertEqual(unpack_from("<iI", partial.metadata, 64), (0, 1))


if __name__ == "__main__":
    unittest.main()
