"""Offline checks of two-plane routing on the nine-product parent graph."""

import ctypes
from dataclasses import replace
from io import BytesIO
from types import SimpleNamespace
import unittest

from examples.kl1_v04.matrix_codec import MatrixCodec

from . import auto_card, chunk_stack, matrix, rect, split, stacked, wide
from .commands import Copy, Launch, View, Wait, check_launch
from .q8_panel import Packing, PanelShape
from .test_chunk_stack import fixture as wide_fixture
from .test_split import RecordingNative, Step, Weight


def packed_view(pd, n, k, offset=64, allocation=0):
    return View(pd, allocation, offset, 3 * (n * k + 64))


def product_pair(weight, n, depth, *, rows=1, folds=1, slot=10):
    pd = weight.owner
    pitch = 3 * n * folds
    submissions = 1 if rows == 1 else 3
    a = View(pd, slot, 0, depth * 32 * submissions)
    unit = View(pd, slot + 1, 0, 128)
    products = View(pd, slot + 2, 64, submissions * (64 + 4 * 32 * pitch))
    maxima = View(pd, slot + 3, 0, 192)
    out = View(pd, slot + 4, 64, 4 * rows * n)
    weights = replace(weight, size=3 * n * depth * folds)
    scales = replace(weight, offset=weight.offset + weight.size - 192, size=192)
    implementation = stacked if rows == 1 else wide
    product = Launch(pd, implementation.PRODUCT, (a, unit, weights, products, 3, folds, 32, pitch, depth, submissions))
    merge = Launch(pd, implementation.REDUCE, (
        replace(products, offset=products.offset + 64 * submissions, size=products.size - 64 * submissions),
        maxima, scales, out, n, folds if rows == 1 else rows, 9,
    ))
    bounds = {key(v): v.offset + v.size for v in (a, unit, weight, products, maxima, out)}
    return (product, merge), bounds, out


def key(view):
    return view.owner, view.allocation


def plans(*geometry):
    return tuple(Packing(v, v, PanelShape(n, k)) for v, n, k in geometry)


class PackSpy:
    def __init__(self):
        self.calls = []

    def __call__(self, raw, length, n, k, planes, destination, available):
        # Each output row, quantized plane, and scale slot is distinguishable.
        payload = b"".join(bytes([(31 * p + row) % 251]) * k for p in range(planes) for row in range(n))
        payload += b"".join(bytes([220 + p]) * 64 for p in range(planes))
        assert len(payload) == available and len(raw) == length
        self.calls.append((raw, n, k, planes, payload))
        ctypes.memmove(destination, payload, available)
        return 0


class RectTest(unittest.TestCase):
    def test_short_folded_and_wide_keep_distinct_product_row_layouts(self):
        for rows, folds, product_rows in ((1, 1, 3), (1, 3, 9), (13, 1, 96), (32, 1, 96)):
            with self.subTest(rows=rows, folds=folds):
                n, depth = 96, 128
                source = packed_view(0, n, depth * folds)
                pair, caps, out = product_pair(source, n, depth, rows=rows, folds=folds)
                step = Step((*pair, Wait(0)), {"output": out})
                (program,), sizes, (weight,), (packing,), _ = rect.compact(
                    (step,), caps, (Weight(0, source),), plans((source, n, depth * folds)), {}, "all",
                )
                product, reducer, fence = program.commands
                physical_pitch = 2 * n * folds
                terms = 1 if rows == 1 else 3
                old_a, old_unit, _, old_product_out = pair[0].arguments[:4]
                self.assertEqual(product.arguments[:2], (old_a, old_unit))
                self.assertEqual(product.arguments[4:], (2, folds, 32, physical_pitch, depth, terms))
                self.assertEqual(product.arguments[3], replace(old_product_out, size=terms * (64 + 32 * physical_pitch * 4)))
                product_data, old_meta, tail, target, *geometry = reducer.arguments
                self.assertEqual(geometry, [n, rows, folds])
                self.assertEqual(rect.spans(tuple(geometry)), (product_rows * physical_pitch * 4, 192, 128, 4 * rows * n))
                self.assertEqual(product_data.offset, product.arguments[3].offset + 64 * terms)
                self.assertEqual(product_data.size, terms * 32 * physical_pitch * 4)
                self.assertEqual(old_meta, pair[1].arguments[1])
                self.assertEqual(tail, replace(weight.view, offset=2 * n * depth * folds, size=128))
                self.assertEqual((target, fence, packing.destination), (out, Wait(0), weight.view))
                for command in (product, reducer):
                    check_launch(command, command.kernel, sizes)

    def test_mixed_precision_relocates_later_weights_and_reduces_only_constant_capacity(self):
        first = packed_view(0, 64, 384)
        second = packed_view(0, 128, 128, first.offset + first.size + 128)
        raw = View(0, 0, second.offset + second.size + 128, 77)
        short, caps_a, out_a = product_pair(first, 64, 128, folds=3)
        long, caps_b, out_b = product_pair(second, 128, 128, rows=13, slot=20)
        raw_use = Launch(0, matrix.kernel("raw_constant_read", 1, 0, lambda a: (64,)), (raw,))
        step = Step((*short, *long, raw_use, Wait(0)), {"short": out_a, "wide": out_b})
        old_caps = caps_a | caps_b | {key(raw): raw.offset + raw.size}
        weights = (Weight(10, first), Weight(20, second), Weight(30, raw))
        shape = plans((first, 64, 384), (second, 128, 128))
        (program,), caps, (a, b, c), packing, _ = rect.compact((step,), old_caps, weights, shape, {}, "deep")
        self.assertEqual(a.view, replace(first, offset=0, size=2 * (64 * 384 + 64)))
        self.assertEqual(b.view, replace(second, offset=a.view.size))
        self.assertEqual(c.view, replace(raw, offset=a.view.size + b.view.size))
        self.assertEqual(caps, old_caps | {(0, 0): c.view.offset + 128})
        self.assertEqual([p.destination for p in packing], [a.view, b.view])
        self.assertIs(program.commands[1].kernel, rect.REDUCE)
        self.assertIs(program.commands[3].kernel, wide.REDUCE)
        self.assertEqual(program.commands[3].arguments[-3:], (128, 13, 9))
        self.assertEqual(program.commands[4].arguments, (c.view,))
        self.assertEqual(program.io, step.io)
        new_bytes = auto_card.estimate((program,), caps, auto_card.Card(page_bytes=64))["page_rounded_buffers"][0]
        limit = auto_card.Card(page_bytes=64, budgets=(new_bytes, 0))
        self.assertEqual(auto_card.estimate((program,), caps, limit)["page_rounded_buffers"], [new_bytes, 0])
        with self.assertRaisesRegex(ValueError, "HBM budget"):
            auto_card.estimate((step,), old_caps, limit)
        with self.assertRaisesRegex(ValueError, "HBM budget"):
            auto_card.estimate((program,), caps, replace(limit, budgets=(new_bytes - 64, 0)))

    def test_real_width_chunks_keep_output_offsets_and_share_remapped_scales(self):
        step, caps, original, y = wide_fixture(65280)
        parents, caps, old_layouts = chunk_stack.transform((step, step), caps, 9)
        (a, b), caps, (weight,), (packing,), layouts = rect.compact(
            parents, caps, (Weight(256, original),), plans((original, 65280, 2048)), old_layouts, "wide",
        )
        self.assertEqual(a, b)
        layout = layouts[weight.view]
        self.assertEqual((layout.outputs, layout.channels_per_chunk), (65280, 32640))
        self.assertEqual(layout.data.size, 2 * 65280 * 2048)
        self.assertEqual(packing.destination, weight.view)
        self.assertEqual(caps[key(weight.view)], layout.data.size + 128)
        products = [op for op in a.commands if isinstance(op, Launch) and op.kernel == stacked.PRODUCT]
        reductions = [op for op in a.commands if isinstance(op, Launch) and op.kernel == rect.REDUCE]
        tile_bytes = 2 * 32640 * 2048
        self.assertEqual([op.arguments[2] for op in products], [
            replace(weight.view, offset=i * tile_bytes, size=tile_bytes) for i in range(2)
        ])
        self.assertEqual([op.arguments[2] for op in reductions], [replace(weight.view, offset=2 * tile_bytes, size=128)] * 2)
        self.assertEqual([op.arguments[3] for op in reductions], [replace(y, offset=y.offset + i * 32640 * 4, size=32640 * 4) for i in range(2)])

    def test_repeated_weight_remains_shared_between_encoder_groups_and_calls(self):
        weight = packed_view(0, 96, 128)
        a, caps_a, out_a = product_pair(weight, 96, 128)
        b, caps_b, out_b = product_pair(weight, 96, 128, rows=13, slot=20)
        parent = Step((*a, *b, Wait(0)), {"one": out_a, "batch": out_b})
        (one, two), caps, (moved,), (packing,), _ = rect.compact(
            (parent, parent), caps_a | caps_b, (Weight(321, weight),), plans((weight, 96, 128)), {}, "all",
        )
        self.assertEqual(one, two)
        self.assertEqual(moved.file_offset, 321)
        self.assertEqual(packing.source, moved.view)
        self.assertEqual(caps[key(moved.view)], 2 * (96 * 128 + 64))
        product_a, sum_a, product_b, sum_b, _ = one.commands
        self.assertEqual(product_a.arguments[2], product_b.arguments[2])
        self.assertEqual(sum_a.arguments[2], sum_b.arguments[2])
        self.assertEqual((sum_a.arguments[3], sum_b.arguments[3]), (out_a, out_b))

    def test_mixed_codec_uses_separate_upload_encoders_for_two_and_three_planes(self):
        selected = View(0, 0, 0, 2 * (32 * 128 + 64))
        retained = View(0, 0, selected.size + 64, 3 * (64 * 128 + 64))
        packed = plans((selected, 32, 128), (retained, 64, 128))
        native = RecordingNative()
        triple, dual = PackSpy(), PackSpy()
        native.lib = SimpleNamespace(kl1m_pack3=triple, kl1m_pack=dual)
        codec = MatrixCodec(native, 6, compact=(selected,))
        active_raw = bytes([210]) * packed[0].shape.bytes
        retained_raw = bytes([220]) * packed[1].shape.bytes
        source = BytesIO(b"#" + active_raw + b"%" + retained_raw)
        codec.upload(native, source, 1, packed[0], 193)
        codec.upload(native, source, 2 + len(active_raw), packed[1], 311)
        (two,), (three,) = dual.calls, triple.calls
        self.assertEqual(two[:4], (active_raw, 32, 128, 2))
        self.assertEqual(three[:4], (retained_raw, 64, 128, 3))
        self.assertEqual(native.read(selected), two[4])
        self.assertEqual(native.read(retained), three[4])

    def split_fixture(self, left=64, right=64, depth=128, *, chunk_left=False):
        full = PanelShape(left + right, depth)
        original = View(0, 44, 0, full.bytes)
        shard_views = (packed_view(0, left, depth), packed_view(1, right, depth))
        weights = tuple(split.SplitWeight(13, view, original, full, first, n) for view, first, n in
                        zip(shard_views, (0, left), (left, right), strict=True))
        caps, commands, layouts = {}, [], {}
        for pd, (view, n) in enumerate(zip(shard_views, (left, right), strict=True)):
            pair, capacities, out = product_pair(view, 32 if pd == 0 and chunk_left else n, depth)
            caps |= capacities
            if pd == 0 and chunk_left:
                one = 3 * 32 * depth
                second_weight = replace(pair[0].arguments[2], offset=view.offset + one)
                commands.extend((*pair, replace(pair[0], arguments=(*pair[0].arguments[:2], second_weight, *pair[0].arguments[3:])),
                                 replace(pair[1], arguments=(*pair[1].arguments[:3], replace(out, offset=out.offset + 128), *pair[1].arguments[4:]))))
                caps[key(out)] += 128
                layouts[view] = chunk_stack.ChunkLayout(n, 32, replace(view, size=3 * n * depth))
            else:
                commands.extend(pair)
        commands.extend((Wait(0), Wait(1)))
        return (Step(tuple(commands), {}),), caps, weights, plans(*[(v, n, depth) for v, n in zip(shard_views, (left, right), strict=True)]), layouts

    def test_split_chunk_codec_quantizes_once_and_uploads_two_planes_with_shared_scales(self):
        steps, caps, old, packing, layouts = self.split_fixture(chunk_left=True)
        _, _, weights, configured, chunked = rect.compact(steps, caps, old, packing, layouts, "all")
        self.assertEqual([(w.original, w.full_shape, w.first_output, w.outputs) for w in weights],
                         [(w.original, w.full_shape, w.first_output, w.outputs) for w in old])
        native = RecordingNative()
        main_encoder, two_planes = PackSpy(), PackSpy()
        native.lib = SimpleNamespace(kl1m_pack3=main_encoder, kl1m_pack=two_planes)
        chunks = [(vars(v), layout.outputs, layout.channels_per_chunk, vars(layout.data)) for v, layout in chunked.items()]
        codec = MatrixCodec(native, 6, chunks, [w.view for w in weights])
        data = bytes(i % 251 for i in range(old[0].full_shape.bytes))
        uploaded = split.upload_weights(native, BytesIO(b"z" * 13 + data), weights, configured, codec, 173)
        self.assertEqual(uploaded, {w.view for w in weights})
        self.assertEqual(main_encoder.calls, [])
        (recorded, n, depth, plane_count, encoded), = two_planes.calls
        self.assertEqual((recorded, n, depth, plane_count), (data, 128, 128, 2))
        full = n * depth
        scales = encoded[2 * full:]
        for weight in weights:
            count = 32 if weight.view in chunked else weight.outputs
            expected = bytearray()
            for first in range(weight.first_output, weight.first_output + weight.outputs, count):
                for plane in range(2):
                    begin = plane * full + first * depth
                    expected.extend(encoded[begin:begin + count * depth])
            self.assertEqual(native.read(weight.view), bytes(expected) + scales)

    def test_rejects_foreign_constant_reads_and_bad_scales(self):
        weight = packed_view(0, 96, 128)
        pair, caps, out = product_pair(weight, 96, 128)
        original = Step((*pair, Wait(0)), {"result": out})
        copied = Copy(weight, View(1, 7, 0, weight.size))
        bad_scale = replace(pair[1], arguments=(*pair[1].arguments[:2], replace(pair[1].arguments[2], size=128), *pair[1].arguments[3:]))
        for graph, message in ((replace(original, commands=(copied, *pair)), "copy of constant"),
                               (replace(original, commands=(pair[0],)), "unpaired product"),
                               (replace(original, commands=(pair[0], bad_scale)), "product metadata"),
                               (replace(original, io={"mutable": weight}), "mutable constant")):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                rect.compact((graph,), caps, (Weight(0, weight),), plans((weight, 96, 128)), {}, "all")

    def test_asymmetric_shards_preserve_one_precision_domain(self):
        for policy, left, right in (("wide", 128, 160), ("extreme", 480, 544)):
            with self.subTest(policy=policy, left=left, right=right):
                steps, caps, weights, packing, layouts = self.split_fixture(left=left, right=right)
                _, _, moved, _, _ = rect.compact(steps, caps, weights, packing, layouts, policy)
                self.assertEqual([w.view.size // (w.outputs * w.full_shape.inputs + 64) for w in moved], [2, 2])
        steps, caps, weights, packing, layouts = self.split_fixture(left=480, right=512)
        with self.assertRaisesRegex(ValueError, "no compatible compact weights"):
            rect.compact(steps, caps, weights, packing, layouts, "extreme")

    def test_rejects_equal_product_of_wrong_declared_dimensions(self):
        weight = packed_view(0, 64, 128)
        pair, caps, _ = product_pair(weight, 128, 64)
        with self.assertRaises(ValueError):
            rect.compact((Step(pair, {}),), caps, (Weight(0, weight),), plans((weight, 64, 128)), {}, "all")

    def test_rejects_live_raw_product_output_view(self):
        weight = packed_view(0, 96, 128)
        pair, caps, _ = product_pair(weight, 96, 128)
        workspace = pair[0].arguments[3]
        target = replace(workspace, owner=1)
        caps[key(target)] = target.offset + target.size
        observer = matrix.kernel("observe_old_product", 1, 0, lambda a: (workspace.size,))
        for step in (Step(pair, {"old_product": workspace}),
                     Step((*pair, Launch(0, observer, (workspace,))), {}),
                     Step((*pair, Wait(0), Copy(workspace, target)), {})):
            with self.subTest(step=step), self.assertRaises(ValueError):
                rect.compact((step,), caps, (Weight(0, weight),), plans((weight, 96, 128)), {}, "all")


if __name__ == "__main__":
    unittest.main()
