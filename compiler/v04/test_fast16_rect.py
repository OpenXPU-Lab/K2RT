# SPDX-License-Identifier: Apache-2.0
"""Check the qualified dual-port row stride and raw-buffer visibility."""

from dataclasses import replace
from unittest import TestCase

from . import fast16_rect, mac14_pipe, matrix_usage, rect, stacked
from .commands import Wait, check_launch
from .test_rect7 import packed_view, plans, product_pair
from .test_split import Step, Weight


def rectangle(*, n=32640, depth=2048, rows=1):
    source = packed_view(0, n, depth)
    pair, caps, output = product_pair(source, n, depth, rows=rows)
    original = Step((*pair, Wait(0)), {"output": output})
    (step,), sizes, *_ = rect.compact(
        (original,), caps, (Weight(256, source),), plans((source, n, depth)), {}, "all",
    )
    return step, sizes


class Fast16RectTest(TestCase):
    def test_same_real_weight_slice_and_six_term_consumer(self):
        step, capacities = rectangle()
        ((after, repeated), updated) = fast16_rect.transform((step, step), capacities)
        self.assertEqual(after, repeated)
        original, old_reduce, fence = step.commands
        product, reduce, new_fence = after.commands
        self.assertIs(original.kernel, stacked.PRODUCT)
        self.assertIs(product.kernel, mac14_pipe.DUAL)
        self.assertIs(reduce.kernel, rect.REDUCE)
        self.assertEqual(product.arguments[:2], (original.arguments[0], original.arguments[2]))
        self.assertEqual(product.arguments[-2:], (65280, 2048))
        result = product.arguments[2]
        self.assertEqual(reduce.arguments[0], result)
        self.assertEqual(reduce.arguments[1:], old_reduce.arguments[1:])
        self.assertEqual(result.size, 3 * 65280 * 4)
        self.assertEqual(updated[result.owner, result.allocation], result.size)
        self.assertEqual(new_fence, fence)
        self.assertEqual(after.io, step.io)
        for command in (product, reduce):
            check_launch(command, command.kernel, updated)
        (group,) = matrix_usage.inventory(after.commands)
        self.assertEqual((group["width"], group["planes"], group["m"], group["terms"]), (32640, 2, 3, 6))
        self.assertEqual(group["useful_int8_macs"], group["submitted_int8_macs"])

    def test_visible_raw_maxima_disable_rewrite(self):
        step, capacities = rectangle()
        old = step.commands[0].arguments[3]
        visible = replace(step, io={**step.io, "raw_maxima": replace(old, size=64)})
        with self.assertRaisesRegex(ValueError, "no private two-plane rectangle"):
            fast16_rect.transform((step, visible), capacities)

    def test_multirow_prefill_is_retained(self):
        prefill, prefill_caps = rectangle(rows=28)
        decode, decode_caps = rectangle()
        capacities = {key: max(prefill_caps[key], decode_caps[key]) for key in prefill_caps}
        (unchanged, paired), _ = fast16_rect.transform((prefill, decode), capacities)
        self.assertEqual(unchanged, prefill)
        self.assertIs(paired.commands[0].kernel, mac14_pipe.DUAL)

    def test_rect_selector_receives_only_full_geometry(self):
        n, depth = 32640, 2048
        source = packed_view(0, n, depth)
        pair, capacities, output = product_pair(source, n, depth)
        original = Step((*pair, Wait(0)), {"output": output})
        visited = []

        def qualified(width, inner):
            visited.append((width, inner))
            return width >= 8 * inner

        args = (original,), capacities, (Weight(256, source),), plans((source, n, depth)), {}
        self.assertEqual(rect.compact(*args, qualified), rect.compact(*args, "extreme"))
        self.assertEqual(visited, [(n, depth)])
        with self.assertRaisesRegex(ValueError, "policy must return a bool"):
            rect.compact(*args, lambda width, inner: 1)
