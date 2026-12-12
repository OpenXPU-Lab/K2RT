# SPDX-License-Identifier: Apache-2.0
from unittest import TestCase

from . import mac14, mac14_pipe, merge7, stacked
from .test_merge7 import fixture
from .test_stacked import launches, lowered_fixture


class Mac14PipeTest(TestCase):
    def test_reuses_three_plane_views_and_merged_consumer(self):
        raw = fixture((512, 640, 96), 2048, 1, 3)
        original, capacities, *_ = merge7.transform(*raw)
        (serial,), existing = mac14.transform(original, capacities)
        (pipelined,), wanted = mac14_pipe.transform(original, capacities)
        self.assertEqual(existing, wanted)
        self.assertEqual(launches(serial, mac14.PRODUCT)[0].arguments, launches(pipelined, mac14_pipe.PRODUCT)[0].arguments)
        self.assertEqual(launches(serial, merge7.REDUCE), launches(pipelined, merge7.REDUCE))
        self.assertEqual(mac14_pipe.PRODUCT.core_count, 8)

    def test_depth_and_width_retain_serial_route(self):
        for k, minimum in ((6144, 32), (2048, 16384)):
            with self.subTest(k=k, minimum=minimum):
                raw, caps, *_ = lowered_fixture((0, k, 1, (4096,)))
                steps, caps = stacked.transform(raw, caps, terms=9, full_depth=True)
                self.assertEqual(mac14.transform(steps, caps), mac14_pipe.transform(steps, caps, min_width=minimum, require_change=False))
                with self.assertRaisesRegex(ValueError, "eight-role geometry"):
                    mac14_pipe.transform(steps, caps, min_width=minimum)

    def test_dual_selection_preserves_original_width_and_eligibility(self):
        for widths, expected in (((512, 640, 128), mac14_pipe.DUAL), ((512, 640, 96), mac14_pipe.PRODUCT)):
            with self.subTest(widths=widths):
                original, caps, *_ = merge7.transform(*fixture(widths, 2048, 1, 3))
                (native,), updated = mac14_pipe.transform(original, caps, dual=True,
                                                         eligible=lambda pd, n, k: n == 3 * sum(widths) and k == 2048)
                (product,) = launches(native, expected)
                self.assertEqual(product.arguments[-2:], (3 * sum(widths), 2048))
                self.assertEqual(updated, caps)
                unchanged = mac14_pipe.transform(original, caps, dual=True, require_change=False,
                                                 eligible=lambda pd, n, k: False)
                self.assertEqual(unchanged, (original, caps))
