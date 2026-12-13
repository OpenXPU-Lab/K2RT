# SPDX-License-Identifier: Apache-2.0
"""Host checks for the two multi17 activation encodings."""

from dataclasses import replace
from struct import pack, unpack
import unittest

from compiler.v04 import multi17, multi17_three, stream16
from compiler.v04.commands import View, Wait
from .multi17_run import case_launches, make_fixture, prepare, tiles
from .multi17_three_run import three_reference
from .flash15.deep_fixture import reference
from .flash15.residual_probe import error


class Multi17(unittest.TestCase):
    def test_four_rows_preserve_each_single_encoding(self):
        tokens, k = 4, 2048
        x, _ = make_fixture(tokens, k, 128, "encoding")
        groups = k // 32
        codes, meta = multi17.packed_reference(x, tokens, groups)
        for token in range(tokens):
            original, old_meta = stream16.packed_reference(x[token * k * 4:(token + 1) * k * 4], groups)
            self.assertEqual(meta[token * len(old_meta):(token + 1) * len(old_meta)], old_meta)
            for group in range(groups):
                start = (group * 2 * tokens + 2 * token) * 32
                self.assertEqual(codes[start:start + 64], original[group * 128:group * 128 + 64])
        self.assertEqual(codes[((groups - 1) * 2 * tokens + 2 * tokens) * 32:], bytes((32 - 2 * tokens) * 32))

    def test_three_digit_invalid_slice_is_independent(self):
        k, n = 2048, 128
        x, _ = make_fixture(2, k, n, "status")
        clean, original = multi17_three.packed_reference(x, 2, k // 32)
        fault = x[:k * 4] + pack("<f", float("inf")) + x[k * 4 + 4:]
        codes, status = multi17_three.packed_reference(fault, 2, k // 32)
        self.assertEqual(status[:128], original[:128])
        self.assertEqual(status[128:136], pack("<iI", 0, 1))
        self.assertEqual(status[136:], original[136:])
        for group in range(k // 32):
            a = group * 256
            self.assertEqual(codes[a:a + 128], clean[a:a + 128])
            expected = bytes(128) if group < 32 else clean[a + 128:a + 256]
            self.assertEqual(codes[a + 128:a + 256], expected)

    def test_pitch_holdout_and_alias_rejection(self):
        _, q = make_fixture(7, 1024, 128, "holdout")
        weights = stream16.prepare_stream_weights(q.ggml(), 128, 1024, 16)
        source, arena, _, _, schedules, _ = prepare(0, 7, 1024, 128, 256, weights)
        self.assertEqual(list(tiles(7, 4)), [(0, 4), (4, 2), (6, 1)])
        self.assertEqual([len(graph) - 1 for graph in schedules.values()], [14, 8, 6])
        self.assertEqual(case_launches(7), 168)
        self.assertTrue(all(graph[-1] == Wait(0) for graph in schedules.values()))
        shape = (2, 128, 32, 256)
        x, a, meta = multi17.pack_spans((2, 32))
        _, w, s, _, y = multi17.product_spans(shape)
        views = tuple(View(0, i, 64, size) for i, size in enumerate((x, a, meta, w, s, y)))
        caps = {(view.owner, view.allocation): view.offset + view.size for view in views}
        self.assertEqual([op.kernel for op in multi17.lower_multi(0, *views, shape, caps)], [multi17.PACK, multi17.PRODUCT])
        with self.assertRaisesRegex(ValueError, "alias"):
            multi17.lower_multi(0, *views[:-1], replace(views[0], size=y), shape, caps)
        self.assertEqual(source.allocation, 0)
        self.assertEqual(arena.allocation, 1)

    def test_third_digit_improves_independent_float64_error(self):
        x, matrix = make_fixture(2, 2048, 128, "digits")
        row = unpack("<2048f", x[:8192])
        exact, dual = reference(matrix, row, row)
        refined = three_reference(matrix, row)
        self.assertGreater(error(dual, exact)["relative_l2"], 1e-5)
        self.assertLess(error(refined, exact)["relative_l2"], 2e-7)


if __name__ == "__main__":
    unittest.main()
