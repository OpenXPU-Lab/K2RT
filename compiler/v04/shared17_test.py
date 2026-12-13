# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from struct import pack_into
from types import SimpleNamespace
import unittest

from .commands import Launch, View, Wait
from . import multi17, multi17_three
from .paired_graph15 import lower
from .q8_panel import Packing, PanelShape
from .q8_simd_v2 import KERNELS
from .shared17 import compact
from .shared17_exact import KERNELS as EXACT
from .stream16 import PACK, PRODUCT
from .test_paired_graph15 import Mock, Step, Weight


class SharedProjectionTest(unittest.TestCase):
    def fixture(self, rows=3):
        n, k, pitch = 256, 2048, 384
        panel = View(0, 0, 0, n*k//32*34)
        retained = View(0, 0, panel.size + 256, 128)
        source = View(0, 1, 0, rows*k*4)
        target = View(0, 2, 64, ((rows-1)*pitch+n)*4)
        prefill = Launch(0, KERNELS[1], (panel, source, target, n, k, rows, pitch))
        decode = Launch(0, KERNELS[0], (panel, replace(source, size=k*4), replace(target, size=n*4), n, k, 1, pitch))
        io = {"output": target, "original_slice": replace(retained, offset=retained.offset+64, size=64)}
        steps = tuple(Step(t, (command, Wait(0)), io) for command, t in ((prefill, rows), (decode, 1)))
        capacities = {(0, 0): retained.offset + retained.size, (0, 1): source.size, (0, 2): target.offset + target.size}
        weights = (Weight(0, panel), Weight(1 << 24, retained))
        packing = (Packing(panel, panel, PanelShape(n, k)),)
        return steps, capacities, weights, packing, SimpleNamespace(KERNELS=KERNELS)

    def test_reuses_one_weight_with_independent_rows_and_keeps_live_nonmatrix_bytes(self):
        steps, caps, weights, packing, simd = self.fixture()
        plan = lower(steps, caps, weights, packing, simd, all_panels=True, stream16=True, shared_weights=True)
        plan, kept = compact(plan, weights, packing)
        self.assertEqual(len(plan.constants), 1)
        self.assertEqual(kept, (replace(weights[1], view=replace(weights[1].view, offset=0)),))
        self.assertEqual(plan.capacities[0, 0], 128)
        self.assertEqual(plan.steps[0].io["original_slice"], View(0, 0, 64, 64))
        packs = [op for step in plan.steps for op in step.commands if isinstance(op, Launch) and op.kernel == PACK]
        products = [op for step in plan.steps for op in step.commands if isinstance(op, Launch) and op.kernel == PRODUCT]
        args = steps[0].commands[0].arguments
        self.assertEqual([op.arguments[0].offset for op in packs], [0, 4*args[4], 8*args[4], 0])
        self.assertEqual([op.arguments[4].offset for op in products], [64, 64+4*args[6], 64+8*args[6], 64])
        self.assertEqual(len({op.arguments[2] for op in packs[:3]}), 3)
        self.assertEqual(len({op.arguments[1:3] for op in products}), 1)
        self.assertEqual(plan.summary()["shared_weights"]["removed_simd_weight_bytes"], weights[0].view.size)

        mock = Mock({slot: size for slot, size in plan.capacities.items() if slot not in caps})
        for view, payload in plan.fixed:
            mock.upload(view, payload)
        prefill_status = plan.status_steps[0]
        for status in prefill_status:
            storage = mock.allocations[status.view.owner, status.view.allocation]
            for offset in status.error_offsets:
                pack_into("<I", storage, status.view.offset+offset, 0)
        amounts = plan.summary()["status_download_bytes_by_step"]
        self.assertEqual([plan.check(mock, step) for step in range(2)], amounts)
        self.assertGreater(amounts[0], amounts[1])
        failed = prefill_status[-1]
        storage = mock.allocations[failed.view.owner, failed.view.allocation]
        pack_into("<I", storage, failed.view.offset+failed.error_offsets[-1], 1)
        with self.assertRaisesRegex(ValueError, "PACK or ADD"):
            plan.check(mock, 0)
        self.assertEqual(plan.check(mock, 1), amounts[1])

    def test_rejects_unlowered_simd_and_unsupported_request(self):
        steps, caps, weights, packing, simd = self.fixture()
        with self.assertRaisesRegex(ValueError, "complete Stream16"):
            lower(steps, caps, weights, packing, simd, shared_weights=True)
        with self.assertRaisesRegex(ValueError, "outside the shared Stream16 storage contract"):
            lower(steps, caps, weights, (), simd, all_panels=True, stream16=True, shared_weights=True)

    def test_two_row_product_and_single_tail_use_identical_weights_and_original_pitch(self):
        steps, caps, weights, packing, simd = self.fixture()
        plan = lower(steps, caps, weights, packing, simd, all_panels=True, stream16=True, shared_weights=True,
                     row_tile=lambda pd, m, n, k, pitch: 2)
        command, tail = [c for c in plan.steps[0].commands if isinstance(c, Launch) and c.kernel in (PRODUCT, multi17.PRODUCT)]
        self.assertEqual(command.kernel, multi17.PRODUCT)
        self.assertEqual(command.arguments[1:3], tail.arguments[1:3])
        self.assertEqual(command.arguments[4:], (View(0, 2, 64, (384+256)*4), 2, 256, 64, 384))
        self.assertEqual(tail.arguments[4], View(0, 2, 64+2*384*4, 256*4))
        self.assertEqual(plan.status_steps[0][0].error_offsets, (4, 68, 132, 196))
        self.assertEqual(plan.summary()["expected"][0]["row_tiles_by_pd"][0], {"1": 1, "2": 1, "4": 0})

    def test_ordered_prefill_uses_same_immutable_weight_views_as_sdnn_decode(self):
        steps, caps, weights, packing, simd = self.fixture()
        plan = lower(steps, caps, weights, packing, simd, all_panels=True, stream16=True,
                     shared_weights=True, exact_prefill=True)
        plan, _ = compact(plan, weights, packing)
        projection = plan.steps[0].commands[0]
        decoder = plan.steps[1].commands[1]
        self.assertEqual((projection.kernel, decoder.kernel), (EXACT[1], PRODUCT))
        self.assertEqual(projection.arguments[:2], decoder.arguments[1:3])
        self.assertEqual(projection.arguments[2:], steps[0].commands[0].arguments[1:])
        self.assertFalse(plan.status_steps[0])
        self.assertTrue(plan.status_steps[1])

    def test_three_digit_variant_reuses_the_same_weights_and_rejects_four_row_tiles(self):
        steps, caps, weights, packing, simd = self.fixture(rows=4)
        options = dict(all_panels=True, stream16=True, shared_weights=True, multi_variant="three")
        plan = lower(steps, caps, weights, packing, simd, row_tile=lambda pd, m, n, k, pitch: 2, **options)
        projection, follow = [c for c in plan.steps[0].commands if isinstance(c, Launch) and c.kernel == multi17_three.PRODUCT]
        decode = plan.steps[1].commands[1]
        self.assertEqual(projection.kernel, multi17_three.PRODUCT)
        self.assertEqual(projection.arguments[1:3], follow.arguments[1:3])
        self.assertEqual(projection.arguments[1:3], decode.arguments[1:3])
        self.assertEqual(len(plan.constants), 1)
        with self.assertRaisesRegex(ValueError, "two tokens"):
            lower(steps, caps, weights, packing, simd, row_tile=lambda pd, m, n, k, pitch: 4, **options)
        with self.assertRaisesRegex(ValueError, "even number"):
            lower(*self.fixture(), row_tile=lambda pd, m, n, k, pitch: 2, **options)


if __name__ == "__main__":
    unittest.main()
