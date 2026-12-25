# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from struct import pack, pack_into
from types import SimpleNamespace
import unittest

from tensor.kl1_hpc_dense import scaleadd
from tensor.kl1_hpc_dense.pack28 import PACK
from tensor.kl1_hpc_dense_compact import chain as compact28

from . import encode20, encode21, group20, stream16
from .commands import Copy, Launch, View, Wait
from .graph20 import Graph20
from .paired_graph15 import Constant, lower, template, upload_wide_stream, Upload
from .q8_panel import Packing, PanelShape
from .q8_simd_v2 import KERNELS
from .shared17 import compact
from .test_paired_graph15 import Mock, Step, Weight


class Policy:
    def choose_m28(self, pd, remaining, n, k, pitch):
        return True

    def choose_m1(self, pd, n, k, *, output_head=False):
        return True

    def report(self):
        return {"test": 1}


class Policy21:
    mode = "both"

    def choose_compact(self, pd, n, k, pitch):
        return True

    def choose_split(self, pd, n, k, *, output_head=False):
        return True

    def report(self):
        return {"test": self.mode}


OPTS = dict(all_panels=True, stream16=True, shared_weights=True, stream16_reuse=True,
            row_tile=lambda pd, remaining, n, k, pitch: 2, multi_variant="three")


class Graph20Test(unittest.TestCase):
    def dense(self, mode, *, n=2048, k=2048, rows=28, pitch=None, fast_pack=False, duplicate=False, policy21=None):
        pitch = pitch or n
        w = View(0, 0, 0, n*k//32*34)
        x = View(0, 1, 0, rows*k*4)
        y = View(0, 2, 0, ((rows-1)*pitch+n)*4)
        first = Launch(0, KERNELS[1], (w, x, y, n, k, rows, pitch))
        second = Launch(0, KERNELS[0], (w, replace(x, size=k*4), replace(y, size=n*4), n, k, 1, pitch))
        steps = tuple(Step(t, (command, Wait(0)), {}) for t, command in ((rows, first), (1, second)))
        if duplicate:
            steps = steps[0], replace(steps[1], commands=(second, second, Wait(0)))
        weights = (Weight(0, w),)
        packing = (Packing(w, w, PanelShape(n, k)),)
        capacities = {(v.owner, v.allocation): v.size for v in (w, x, y)}
        plan = lower(steps, capacities, weights, packing, SimpleNamespace(KERNELS=KERNELS),
                     **OPTS, graph20=Graph20(mode, Policy(), fast_pack, policy21))
        return compact(plan, weights, packing)[0], first

    def test_m28_and_m1_share_the_original_weight_planes_and_check_all_records(self):
        plan, first = self.dense("both")
        packer, product, finish, wait = plan.steps[0].commands
        _, single, _ = plan.steps[1].commands
        self.assertEqual((packer.kernel, product.kernel, finish.kernel, single.kernel),
                         (PACK, scaleadd.PRODUCT, scaleadd.STAGES["finish"][0], group20.PRODUCT))
        self.assertEqual(packer.arguments[0], first.arguments[1])
        self.assertEqual(product.arguments[1:3], single.arguments[1:3])
        self.assertEqual(finish.arguments[2], first.arguments[2])
        self.assertEqual(wait, Wait(0))
        self.assertEqual(len(plan.constants), 1)
        self.assertNotIn((0, 0), plan.capacities)
        self.assertEqual(plan.summary()["graph20"]["providers"], ("m28", "m1"))
        dense_status, = plan.status_steps[0]
        self.assertEqual(dense_status.error_offsets, tuple(range(4, 28*2*64, 64)))
        self.assertEqual(dense_status.view, packer.arguments[2])
        self.assertEqual(dense_status.view, finish.arguments[1])
        mock = Mock({(0, dense_status.view.allocation): dense_status.view.offset + dense_status.view.size})
        self.assertEqual(plan.check(mock, 0), dense_status.view.size)
        pack_into("<I", mock.allocations[0, dense_status.view.allocation], dense_status.view.offset + dense_status.error_offsets[-1], 1)
        with self.assertRaisesRegex(ValueError, "PACK or ADD"):
            plan.check(mock, 0)

    def test_ablations_and_unmeasured_shapes(self):
        control, _ = self.dense("control")
        m28, _ = self.dense("m28")
        m1, _ = self.dense("m1")
        self.assertEqual(control.steps[0].commands, m1.steps[0].commands)
        self.assertEqual(control.inventory[1]["physical_launches"], m28.inventory[1]["physical_launches"])
        self.assertEqual(m28.steps[1].commands[-2].kernel, stream16.PRODUCT)
        self.assertEqual(m1.steps[1].commands[-2].kernel, group20.PRODUCT)
        self.assertEqual(len({plan.digest for plan in (control, m28, m1)}), 3)
        with self.assertRaisesRegex(ValueError, "did not select"):
            self.dense("m28", rows=26)
        with self.assertRaisesRegex(ValueError, "did not select"):
            self.dense("m28", pitch=2176)

    def test_fast_pack_keeps_reused_encoding_and_all_original_state_and_output_views(self):
        control, _ = self.dense("both", duplicate=True)
        fast, _ = self.dense("both", duplicate=True, fast_pack=True)
        self.assertEqual(fast.steps[0], control.steps[0])
        self.assertEqual(fast.status_steps, control.status_steps)
        self.assertEqual(fast.capacities, control.capacities)
        self.assertEqual(fast.steps[1].commands[1:], control.steps[1].commands[1:])
        pack = fast.steps[1].commands[0]
        self.assertEqual(pack.kernel, encode20.PACK)
        self.assertEqual(pack.arguments[:3], control.steps[1].commands[0].arguments[:3])
        self.assertEqual(pack.arguments[3:], (1, 64, 5))
        self.assertEqual(fast.inventory[1]["stream16_reused_packs"], [1, 0])
        self.assertEqual(fast.inventory[1]["graph20_fast_pack_by_pd"], [1, 0])
        self.assertEqual(fast.graph20["providers"], ("m28", "m1", "encode"))

    def test_compact_and_split_bind_only_reviewed_kernels_and_retained_weight_planes(self):
        old, _ = self.dense("auto", fast_pack=True, duplicate=True)
        plan, _ = self.dense("auto", fast_pack=True, duplicate=True, policy21=Policy21())
        packed, dense, finished, _ = plan.steps[0].commands
        peak, single, product, reuse, _ = plan.steps[1].commands
        self.assertEqual((packed.kernel, dense.kernel, finished.kernel),
                         (compact28.PACK, compact28.PRODUCT, compact28.contract.FINISH))
        self.assertEqual((peak.kernel, single.kernel, product.kernel, reuse.kernel),
                         (encode21.PEAK, encode21.PACK, group20.PRODUCT, group20.PRODUCT))
        self.assertEqual(peak.arguments[1], single.arguments[1])
        self.assertEqual(single.arguments[2:4], (product.arguments[0], product.arguments[3]))
        self.assertEqual(product.arguments, reuse.arguments)
        self.assertEqual(dense.arguments[1:3], product.arguments[1:3])
        self.assertEqual(plan.status_steps[1][0].view, product.arguments[3])
        self.assertEqual(len(plan.constants), 1)
        self.assertLess(sum(plan.capacities.values()), sum(old.capacities.values()))
        peak_view = peak.arguments[1]
        self.assertEqual(peak_view.size, 1024)
        guards = {view.offset for view, _ in plan.guards if view.owner == peak_view.owner and view.allocation == peak_view.allocation}
        self.assertIn(peak_view.offset - 64, guards)
        self.assertIn(peak_view.offset + peak_view.size, guards)
        self.assertEqual(plan.graph20["providers"], ("m1", "compact", "split"))
        self.assertEqual(plan.graph20["status_records_by_step"], old.graph20["status_records_by_step"])
        self.assertEqual(plan.inventory[1]["stream16_reused_packs"], [1, 0])

    def test_terminal_head_keeps_peer_copy_and_original_tail(self):
        n, k = 65280, 2048
        weights = tuple(Weight(pd*n*k//32*34, View(pd, 0, 0, n*k//32*34)) for pd in (0, 1))
        packing = tuple(Packing(w.view, w.view, PanelShape(n, k)) for w in weights)
        xs = tuple(View(pd, 1, 0, k*4) for pd in (0, 1))
        ys = tuple(View(pd, 2, 0, n*4) for pd in (0, 1))
        terminal = replace(ys[0], size=n*8)
        copy_a = Copy(*xs)
        copy_b = Copy(ys[1], replace(ys[0], offset=n*4))
        cmds = tuple(Launch(pd, KERNELS[0], (weights[pd].view, xs[pd], ys[pd], n, k, 1, (2-pd)*n)) for pd in (0, 1))
        step = Step(1, (copy_a, *cmds, Wait(0), Wait(1), copy_b), {"logits": terminal})
        capacities = {(v.owner, v.allocation): v.size for v in (weights[0].view, weights[1].view, *xs, terminal, ys[1])}
        plan = lower((step, step), capacities, weights, packing, SimpleNamespace(KERNELS=KERNELS),
                     **OPTS, graph20=Graph20("m1", Policy()))
        self.assertEqual(len(plan.constants), 2)
        self.assertEqual(plan.summary()["stream16_shapes"], [(k, 256)])
        self.assertEqual(plan.steps[0].commands[0], copy_a)
        self.assertEqual(plan.steps[0].commands[-3:], (Wait(0), Wait(1), copy_b))
        products = [cmd for cmd in plan.steps[0].commands if isinstance(cmd, Launch)
                    and cmd.kernel in (group20.PRODUCT, stream16.PRODUCT)]
        self.assertEqual([cmd.arguments[5] for cmd in products], [65024, 256] * 2)
        for head, tail in zip(products[::2], products[1::2], strict=True):
            self.assertEqual(head.arguments[0], tail.arguments[0])
            for main, last in zip(head.arguments[1:3] + head.arguments[4:5],
                                  tail.arguments[1:3] + tail.arguments[4:5], strict=True):
                self.assertEqual(main.offset + main.size, last.offset)

    def test_chunked_wide_upload_matches_whole_plane_with_fragment_boundary(self):
        n, k = 6272, 1024
        row = k//32*34
        data = b"".join((pack("<e", (i % 5 + 1) / 16) + bytes([i % 127])*32) * (k//32) for i in range(n))
        cut = 3968 * row
        file = BytesIO(b"\x00" * 64 + data[:cut] + b"\x00" * 64 + data[cut:])
        part = Constant(0, k, n, ((64, cut), (128+cut, len(data)-cut)))
        shape = template(k, n, True)
        regions = [shape.regions[i] for i in shape.constants]
        payload = bytearray(sum(region.end-region.start for region in regions))
        view = View(0, 0, 64, len(payload))

        def collect(slice_view, chunk):
            start = slice_view.offset - view.offset
            self.assertEqual(len(chunk), slice_view.size)
            self.assertTrue(0 <= start <= len(payload)-slice_view.size)
            payload[start:start+slice_view.size] = chunk

        upload_wide_stream(collect, file, Upload(view, part))
        expected = stream16.model_projection(k, n, data).initial
        sealed = b"".join(expected[region.start:region.end] for region in regions)
        self.assertEqual(sha256(payload).hexdigest(), sha256(sealed).hexdigest())


if __name__ == "__main__":
    unittest.main()
