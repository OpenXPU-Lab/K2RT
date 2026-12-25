# SPDX-License-Identifier: Apache-2.0
"""Check the stream16 host memory layout and fallback equivalence."""

from dataclasses import replace
from io import BytesIO
from struct import pack, pack_into, unpack_from
import unittest

from .commands import Launch, View, Wait
from .paired_graph15 import lower
from .paired_tiles15 import weight_chunks
from .packed_math import prepare_weights
from .q8_panel import Packing, PanelShape
from .stream16 import PACK, PRODUCT, lower_stream, pack_spans, packed_reference, prepare_stream_weights, product_spans
from .test_paired_graph15 import CONTRACT, K, N, ROW, SIMD, Mock, Step, Weight, fixture


class Stream16(unittest.TestCase):
    def test_packed_activation_per_slice_and_group(self):
        groups = 64
        raw = pack("<2048f", *((i % 17 - 8) / (4 if i >= 1024 else 256) for i in range(2048)))
        codes, meta = packed_reference(raw, groups)
        self.assertEqual((len(raw), len(codes), len(meta)), pack_spans((groups,)))
        self.assertEqual(unpack_from("<ii", meta, 0), (-11, 0))
        self.assertEqual(unpack_from("<ii", meta, 64), (-5, 0))
        self.assertTrue(all(codes[g * 128 + 64:(g + 1) * 128] == bytes(64) for g in range(groups - 1)))
        self.assertEqual(codes[(groups - 1) * 128 + 64:], bytes(960))

    def test_interleave_retains_each_original_n32_tile(self):
        for mode in (16, 18):
            n, k = 129, 2048
            first, second = (b"".join(pack("<e", 2 ** (-8 + (k0 % 4))) +
                                     bytes([(channel + k0) % 251]) * (32 if mode == 16 else 16)
                                     for channel in range(n) for k0 in range(start, start + 32))
                             for start in (0, 32))
            pitch = 32 * (34 if mode == 16 else 18)
            raw = b"".join(a[i:i + pitch] for i in range(0, len(first), pitch) for a in (first, second))
            result = prepare_stream_weights(raw, n, k, mode)
            self.assertEqual(result.physical_n, 256)
            cached = [prepare_weights(chunk, n, 1024, mode).shards[0] for chunk in weight_chunks(raw, n, k, mode)]
            w_stride = len(cached[0].w) // 8
            stride_s = len(cached[0].scales) // 8
            for tile in range(8):
                for index, shard in enumerate(cached):
                    lo = (2 * tile + index) * w_stride
                    scale_lo = (2 * tile + index) * stride_s
                    self.assertEqual(result.codes[lo:lo + w_stride], shard.w[tile * w_stride:(tile + 1) * w_stride])
                    self.assertEqual(result.scales[scale_lo:scale_lo + stride_s],
                                     shard.scales[tile * stride_s:(tile + 1) * stride_s])

    def test_resident_view_mismatch_and_aligned_geometry(self):
        shape = 6144, 192, 18, 0
        x, codes, metadata = pack_spans((shape[1],))
        _, w, s, _, y = product_spans(shape)
        views = tuple(View(0, i, 64, length) for i, length in enumerate((x, codes, metadata, w, s, y)))
        caps = {(v.owner, v.allocation): v.offset + v.size for v in views}
        expect = (PACK, PRODUCT)
        self.assertEqual(tuple(op.kernel for op in lower_stream(0, *views, shape, caps)), expect)
        with self.assertRaisesRegex(ValueError, "alias"):
            lower_stream(0, *views[:-1], views[0], shape, caps)
        with self.assertRaisesRegex(ValueError, "K1024"):
            pack_spans((193,))

    def test_full_graph_cold_upload_and_each_slice_status(self):
        step, capacities, weights, packing = fixture()
        prefill = replace(step, tokens=28)
        plan = lower((prefill, step), capacities, weights, packing, CONTRACT, stream16=True)
        self.assertIs(plan.steps[0], prefill)
        self.assertEqual(plan.steps[1].commands[-2:], step.commands[-2:])
        self.assertEqual(plan.summary()["stream16_shapes"], [(K, N)])
        self.assertEqual(plan.inventory[1]["physical_launches"], [2, 0])
        mock = Mock({key: size for key, size in plan.capacities.items() if key not in capacities})
        fragments = plan.constants[0].constant.fragments
        raw = bytearray(sum(fragments[-1]))
        for index, (offset, size) in enumerate(fragments, 1):
            raw[offset:offset + size] = (pack("<e", .125 * index) + bytes([index]) * 32) * (size // 34)
        self.assertEqual(plan.upload(mock, BytesIO(raw)), plan.summary()["uploaded_bytes"])
        product, = (op for op in plan.steps[1].commands if isinstance(op, Launch) and op.kernel == PRODUCT)
        self.assertEqual(product.arguments[4], step.commands[0].arguments[2])
        codes, scales = map(mock.download, product.arguments[1:3])
        self.assertEqual((codes[0], codes[N // 2 * K]), (1, 2))
        self.assertEqual(unpack_from("<e", scales, 0), (.125,))
        self.assertEqual(unpack_from("<e", scales, N // 2 * K // 32 * 2), (.25,))

        status, = plan.status_steps[1]
        self.assertEqual(status.error_offsets, (4, 68))
        body = mock.allocations[status.view.owner, status.view.allocation]
        for offset in status.error_offsets:
            pack_into("<I", body, status.view.offset + offset, 0)
        self.assertEqual(plan.check(mock, 1), plan.summary()["status_download_bytes"])
        for offset in status.error_offsets:
            pack_into("<I", body, status.view.offset + offset, 1)
            with self.assertRaisesRegex(ValueError, "PACK or ADD"):
                plan.check(mock, 1)
            pack_into("<I", body, status.view.offset + offset, 0)

    def test_reuse_across_wide_fragments_until_a_fence(self):
        n = 4096 + 3840
        weight, x, y = View(0, 0, 0, n * ROW), View(0, 1, 0, K * 4), View(0, 2, 64, n * 4)
        command = Launch(0, SIMD, (weight, x, y, n, K, 1, n))
        step = Step(1, (command, Wait(0), command, Wait(0)), {})
        caps = {(0, v.allocation): v.offset + v.size for v in (weight, x, y)}
        original = lower((step, step), caps, (Weight(0, weight),), (Packing(weight, weight, PanelShape(n, K)),),
                         CONTRACT, all_panels=True, stream16=True)
        reused = lower((step, step), caps, (Weight(0, weight),), (Packing(weight, weight, PanelShape(n, K)),),
                       CONTRACT, all_panels=True, stream16=True, stream16_reuse=True)
        self.assertEqual(reused.inventory[1]["stream16_reused_packs"], [2, 0])
        self.assertEqual(reused.inventory[1]["physical_launches"], [6, 0])
        self.assertEqual(original.inventory[1]["physical_launches"], [8, 0])
        for begin in (0, 4):
            pack, left, right, fence = reused.steps[1].commands[begin:begin+4]
            self.assertEqual((pack.kernel, left.kernel, right.kernel, fence), (PACK, PRODUCT, PRODUCT, Wait(0)))
            self.assertEqual((left.arguments[0], left.arguments[3]), pack.arguments[1:3])
            self.assertEqual((right.arguments[0], right.arguments[3]), pack.arguments[1:3])
            self.assertEqual(left.arguments[4], replace(y, size=4096 * 4))
            self.assertEqual(right.arguments[4], replace(y, offset=y.offset + 4096 * 4, size=3840 * 4))
        states = reused.status_steps[1]
        self.assertEqual([status.view for status in states],
                         [reused.steps[1].commands[i].arguments[2] for i in (0, 4)])
        self.assertNotEqual(states[0].view, states[1].view)
        self.assertLess(reused.summary()["status_download_bytes"], original.summary()["status_download_bytes"])

    def test_reuse_requires_the_same_live_owner_and_source(self):
        step, caps, weights, packing = fixture()
        (local, *_) = step.commands
        source, target = local.arguments[1:3]
        peer_weight = replace(local.arguments[0], owner=1, allocation=1)
        peer_src = replace(source, owner=1, allocation=2)
        peer_dst = replace(target, owner=1, allocation=3)
        peer = replace(local, owner=1, arguments=(peer_weight, peer_src, peer_dst, *local.arguments[3:]))
        different_source = replace(local, arguments=(local.arguments[0], target, source, *local.arguments[3:]))
        step = replace(step, commands=(local, peer, local, peer, different_source, local, Wait(0), Wait(1)))
        caps.update({(v.owner, v.allocation): v.offset+v.size for v in (peer_weight, peer_src, peer_dst)})
        weights = (*weights, Weight(128, peer_weight))
        packing = (*packing, Packing(peer_weight, peer_weight, PanelShape(N, K)))
        reused = lower((step,), caps, weights, packing, CONTRACT, preserve_first=False, stream16=True, stream16_reuse=True)
        self.assertEqual(reused.inventory[0]["stream16_reused_packs"], [1, 1])
        self.assertEqual(reused.inventory[0]["physical_launches"], [7, 3])
        products = [op for op in reused.steps[0].commands if isinstance(op, Launch) and op.kernel == PRODUCT]
        self.assertEqual([op.owner for op in products], [0, 1, 0, 1, 0, 0])
        self.assertEqual([op.arguments[3].owner for op in products], [0, 1, 0, 1, 0, 0])
        self.assertEqual(products[0].arguments[3], products[2].arguments[3])
        self.assertEqual(products[1].arguments[3], products[3].arguments[3])
        self.assertEqual(len({op.arguments[3] for op in products}), 4)


if __name__ == "__main__":
    unittest.main()
