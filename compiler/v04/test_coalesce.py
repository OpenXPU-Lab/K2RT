"""CPU tests for joined constants and column-wise matrix reconstruction."""

from collections import Counter
from dataclasses import dataclass, replace
from io import BytesIO
import unittest

from . import coalesce, matrix, q8_simd_v2
from .commands import Copy, Launch, View, Wait, check_launch
from .q8_panel import Packing, PanelShape


@dataclass(frozen=True)
class Weight:
    file_offset: int
    view: View


@dataclass(frozen=True)
class Step:
    commands: tuple
    layers: dict
    io: dict


class CoalesceTest(unittest.TestCase):
    def setUp(self):
        self.kernels = q8_simd_v2.KERNELS
        self.shapes = PanelShape(32, 128), PanelShape(64, 128)
        v1 = View(0, 0, 0, self.shapes[0].bytes)
        v2 = View(0, 0, 8192, self.shapes[1].bytes)
        self.weights = Weight(86016, v1), Weight(4096, v2)
        self.packing = tuple(Packing(w.view, w.view, shape) for w, shape in zip(self.weights, self.shapes, strict=True))
        self.caps = {(0, 0): 32768, (0, 1): 16384, (0, 2): 16384}

    def step(self, rows, gap=0, fence=False, layer=False):
        kernel = self.kernels[rows != 1]
        x = View(0, 1, 0, rows * 128 * 4)
        y1 = View(0, 2, 0, rows * 32 * 4)
        y2 = View(0, 2, y1.size + gap, rows * 64 * 4)
        first, second = [Launch(0, kernel, (w.view, x, y, shape.outputs, shape.inputs, rows, shape.outputs))
                         for w, y, shape in zip(self.weights, (y1, y2), self.shapes, strict=True)]
        middle = (Wait(0),) if fence else ()
        return Step((first, *middle, second, Wait(0)), {0: 0} if layer else {}, {(0, "queries"): y1, (0, "keys"): y2})

    def build(self, steps, caps=None, weights=None, **kwargs):
        return coalesce.compile(steps, self.caps if caps is None else caps, self.weights if weights is None else weights,
                                self.packing, self.kernels, 4, allow_changed_weight_scale=True, **kwargs)

    def test_both_phases_share_one_joined_constant_and_preserve_layout(self):
        steps = self.step(1), self.step(3)
        lowered, capacity, weights, packing = self.build(steps)
        self.assertEqual(len(weights), 1)
        self.assertIsInstance(weights[0], coalesce.JoinedWeight)
        self.assertEqual(weights[0].fragments, tuple((w.file_offset, w.view.size) for w in self.weights))
        self.assertEqual(packing[0].shape, PanelShape(96, 128))
        self.assertEqual(weights[0].view.size, (96 * 128 + 64) * 2)
        self.assertNotIn((0, 0), capacity)
        self.assertEqual([s.io for s in lowered], [s.io for s in steps])

        for step, result in zip(steps, lowered, strict=True):
            counts = Counter(op.kernel for op in result.commands if isinstance(op, Launch))
            self.assertEqual(counts[matrix.FC], 1)
            self.assertEqual(counts[matrix.SUM], 1 if result is lowered[0] else 2)
            self.assertFalse(any(isinstance(op, Copy) for op in result.commands))
            self.assertEqual(sum(isinstance(op, Wait) for op in result.commands), 1)
            for op in result.commands:
                if isinstance(op, Launch):
                    check_launch(op, op.kernel, capacity)
            fc = next(op for op in result.commands if isinstance(op, Launch) and op.kernel == matrix.FC)
            sums = [op for op in result.commands if isinstance(op, Launch) and op.kernel == matrix.SUM]
            self.assertEqual(fc.arguments[2], weights[0].view)
            out = fc.arguments[3]
            partial_size = 32 * 96 * 4

            # Use distinct synthetic FP32 partial values to check every output lane.
            # Real generated SDK partials depend on the separately admitted weight maxima.
            destination = {}
            for reconstruction in sums:
                *parts, target, rows, n, stride, pitch, terms = reconstruction.arguments
                self.assertEqual((stride, terms), (96, 4))
                for row in range(rows):
                    for col in range(n):
                        values = []
                        for term, src in enumerate(parts):
                            term_base = out.offset + 4 * 64 + term * partial_size
                            column = (src.offset - term_base) // 4 + row * stride + col
                            values.append(float(term * 10000 + column))
                        address = target.offset // 4 + row * pitch + col
                        self.assertNotIn(address, destination)
                        destination[address] = sum(values)
            column = 0
            expected = {}
            for old in step.commands[:-1]:
                _, _, y, n, _, rows, pitch = old.arguments
                for row in range(rows):
                    for col in range(n):
                        expected[y.offset // 4 + row * pitch + col] = 60000 + 4 * (row * 96 + column + col)
                column += n
            self.assertEqual(destination, expected)

    def test_fragment_order_and_split_reads(self):
        _, _, weights, _ = self.build((self.step(1),))
        first, second = [bytes([n]) * weight.view.size for n, weight in enumerate(self.weights, 1)]
        image = bytearray(120000)
        for w, data in zip(self.weights, (first, second), strict=True):
            image[w.file_offset:w.file_offset + len(data)] = data
        source = coalesce.weight_source(BytesIO(image), weights)
        source.seek(weights[0].file_offset)
        self.assertEqual(source.read(len(first) - 1), first[:-1])
        self.assertEqual(source.read(2), first[-1:] + second[:1])
        self.assertEqual(source.read(len(second)), second[1:])
        source.seek(self.weights[1].file_offset)
        self.assertEqual(source.read(len(second)), second)
        source.seek(weights[0].file_offset)
        self.assertEqual(source.read(len(first) + len(second)), first + second)
        bad = coalesce.weight_source(BytesIO(b"short"), weights)
        bad.seek(weights[0].file_offset)
        with self.assertRaisesRegex(ValueError, "truncated"):
            bad.read(2)

    def test_inconsistent_uses_remain_unmerged(self):
        for step in (self.step(3, gap=64), self.step(3, fence=True), self.step(3, layer=True)):
            with self.subTest(step=step):
                _, _, weights, _ = self.build((self.step(1), step))
                self.assertTrue(all(not isinstance(w, coalesce.JoinedWeight) for w in weights))

    def test_contract_and_source_overlap_restrictions(self):
        step = self.step(1)
        with self.assertRaisesRegex(ValueError, "explicit four-term"):
            coalesce.compile((step,), self.caps, self.weights, self.packing, self.kernels, 4)
        with self.assertRaisesRegex(ValueError, "explicit four-term"):
            coalesce.compile((step,), self.caps, self.weights, self.packing, self.kernels, 6, allow_changed_weight_scale=True)
        with self.assertRaisesRegex(ValueError, "single owner"):
            self.build((step,), caps=self.caps | {(1, 0): 4096})
        duplicate = (self.weights[0], replace(self.weights[1], file_offset=self.weights[0].file_offset + 64))
        _, _, original, _ = self.build((step,), weights=duplicate)
        self.assertTrue(all(not isinstance(w, coalesce.JoinedWeight) for w in original))
        _, _, narrow, _ = self.build((step,), max_width=64)
        self.assertTrue(all(not isinstance(w, coalesce.JoinedWeight) for w in narrow))


if __name__ == "__main__":
    unittest.main()
