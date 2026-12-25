# SPDX-License-Identifier: Apache-2.0
import unittest

from compiler.v04.commands import View
from tensor.kl1_hpc_exact.contract import pack_spans

from .contract import spans
from .lowering import ENCODE, PEAK, SHIFTS, lower_pack, scratch_bytes, shape_params


class LoweringTests(unittest.TestCase):
    def test_all_legacy_shapes_and_both_owners(self):
        for shape in SHIFTS:
            sizes = spans(shape_params(shape))
            source, scratch, codes, meta = sizes
            self.assertEqual((source, codes, meta), pack_spans((*shape, 0)))
            self.assertEqual(scratch, scratch_bytes(shape))
            for variant, encoding in ENCODE.items():
                for owner in (0, 1):
                    with self.subTest(shape=shape, variant=variant, owner=owner):
                        limits = {(owner, i): size for i, size in enumerate(sizes)}
                        views = tuple(View(owner, i, 0, size) for i, size in enumerate(sizes))
                        peak, encode = lower_pack(owner, *views, shape, limits, variant=variant)
                        self.assertEqual((peak.kernel, encode.kernel), (PEAK, encoding))
                        self.assertEqual((peak.owner, encode.owner), (owner, owner))
                        self.assertEqual(peak.arguments[:2], encode.arguments[:2])
                        self.assertEqual(encode.arguments[:4], views)
                        for invalid in (views[0], View(1 - owner, 1, 0, scratch), View(owner, 1, 0, 64)):
                            with self.assertRaises(ValueError):
                                lower_pack(owner, views[0], invalid, *views[2:], shape, limits, variant=variant)

    def test_unqualified_shapes(self):
        for shape in ((2, 64), (4, 32), (1, 160), (True, 64), (1, 64.0), (1, 64, 3)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                shape_params(shape)


if __name__ == "__main__":
    unittest.main()
