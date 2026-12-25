# SPDX-License-Identifier: Apache-2.0
"""Host lowering tests for compact native MAC with stacked and merged reducers."""

from dataclasses import replace
from unittest import TestCase

from . import mac14, merge7, stacked
from .commands import Copy
from .test_merge7 import fixture
from .test_stacked import launches, lowered_fixture


class Mac14Test(TestCase):
    def test_existing_views_and_consumer_order(self):
        for k in (2048, 6144):
            with self.subTest(k=k):
                origin, capacities, _, _ = lowered_fixture((0, k, 1, (4096,)))
                (step,), caps = stacked.transform(origin, capacities, terms=9, full_depth=True)
                (after,), updated = mac14.transform((step,), caps)
                (old,), (new,) = launches(step, stacked.PRODUCT), launches(after, mac14.PRODUCT)
                (reduce,), (current,) = launches(step, stacked.REDUCE), launches(after, stacked.REDUCE)
                self.assertEqual(new.arguments[:2], (old.arguments[0], old.arguments[2]))
                self.assertEqual(current.arguments[0], replace(reduce.arguments[0], size=3 * old.arguments[-3] * 4))
                self.assertEqual(current.arguments[1:], reduce.arguments[1:])
                if k == 2048:
                    self.assertEqual(updated, caps)
                    self.assertEqual(new.arguments[2], current.arguments[0])
                else:
                    (join,) = launches(after, mac14.FINISH)
                    self.assertEqual(join.arguments, (new.arguments[2], current.arguments[0], old.arguments[-3], 6))
                    self.assertEqual(updated[(new.owner, new.arguments[2].allocation)], new.arguments[2].size)

    def test_merged_reducer_keeps_all_scale_and_output_views(self):
        original = fixture((512, 640, 96), 2048, 1, 3)
        (merged,), caps, *_ = merge7.transform(*original)
        (current,), _ = mac14.transform((merged,), caps)
        (old,), (new,) = launches(merged, merge7.REDUCE), launches(current, merge7.REDUCE)
        self.assertEqual(old.arguments[1:], new.arguments[1:])
        product, = launches(current, mac14.PRODUCT)
        self.assertEqual(product.arguments[2], new.arguments[0])

    def test_folds_and_observable_scratch_retain_xdnn(self):
        origin, caps, _, _ = lowered_fixture((0, 6144, 1, (128,)))
        folded, caps = stacked.transform(origin, caps, terms=9)
        self.assertEqual(mac14.transform(folded, caps, require_change=False), (folded, caps))
        (raw,), caps, *_ = fixture((128, 256, 512), 2048, 1, 3)
        fp = launches(raw, stacked.PRODUCT)[0].arguments[3]
        held = replace(raw, io={"observed": replace(fp, size=64)})
        self.assertEqual(mac14.transform((held,), caps, require_change=False), ((held,), caps))
        pipe = replace(raw, commands=(*raw.commands, Copy(replace(fp, size=64), replace(fp, owner=1, size=64))))
        self.assertEqual(mac14.transform((pipe,), caps, require_change=False), ((pipe,), caps))
