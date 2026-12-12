# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from unittest import TestCase

from . import mac14_fold, stacked
from .test_stacked import launches, lowered_fixture


class Mac14FoldTest(TestCase):
    def test_preserves_raw_views_and_reducer_scales(self):
        source, caps, *_ = lowered_fixture((0, 6144, 1, (1024,)))
        original, caps = stacked.transform(source, caps, terms=9)
        (changed,), returned = mac14_fold.transform(original, caps)
        old, = launches(original[0], stacked.PRODUCT)
        old_reduce, = launches(original[0], stacked.REDUCE)
        current, = launches(changed, mac14_fold.PRODUCT)
        reduce, = launches(changed, mac14_fold.REDUCE)
        self.assertEqual(returned, caps)
        self.assertEqual(current.arguments[:2], (old.arguments[0], old.arguments[2]))
        self.assertEqual(current.arguments[2], reduce.arguments[0])
        self.assertEqual(current.arguments[-1], 1024)
        self.assertEqual(reduce.arguments[1:], (*old_reduce.arguments[1:4], 1024, 9))
        self.assertEqual(changed.io, original[0].io)

    def test_visible_original_product_retains_stacked_submission(self):
        source, caps, *_ = lowered_fixture((0, 6144, 1, (1024,)))
        (step,), caps = stacked.transform(source, caps, terms=9)
        old, = launches(step, stacked.PRODUCT)
        exposed = replace(step, io={"visible": replace(old.arguments[3], size=64)})
        self.assertEqual(mac14_fold.transform((exposed,), caps, require_change=False), ((exposed,), caps))

    def test_already_initialized_panels_and_real_zero_tail(self):
        source, caps, *_ = lowered_fixture((0, 6144, 1, (1024,)))
        (old,), caps = stacked.transform(source, caps, terms=9)
        (fold,), _ = mac14_fold.transform((old,), caps)
        emitted = []

        class Native:
            def upload(self, view, data):
                emitted.append((view, data))

        mac14_fold.initialize(Native(), (fold.commands, old.commands))
        self.assertEqual(emitted, [])
        mac14_fold.initialize(Native(), (fold.commands,))
        self.assertEqual(len(emitted), 1)
        view, data = emitted[0]
        self.assertEqual(view.offset, 9 * 2048)
        self.assertEqual(view.size, 23 * 2048)
        self.assertEqual(data, bytes(view.size))
