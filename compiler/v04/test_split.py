"""Host checks for matrix shard placement and shared encoded weight scales."""

import ctypes as c
from dataclasses import dataclass, replace
from io import BytesIO
import unittest

from . import matrix, q8_simd_v2, split
from .commands import Copy, Launch, View, Wait
from .q8_panel import Packing, PanelShape


@dataclass(frozen=True)
class Weight:
    file_offset: int
    view: View


@dataclass(frozen=True)
class Step:
    commands: tuple
    io: dict


class RecordingNative:
    session = object()

    def __init__(self):
        self.writes = {}

    def location(self, view):
        return view.owner, view.allocation, view.offset

    def call(self, operation, session, owner, allocation, offset, pointer, size):
        assert operation == "upload" and session is self.session
        for index, value in enumerate(c.string_at(pointer, size)):
            address = owner, allocation, offset + index
            assert address not in self.writes
            self.writes[address] = value

    def read(self, view):
        return bytes(self.writes[view.owner, view.allocation, i] for i in range(view.offset, view.offset + view.size))


class Codec:
    def __init__(self, planes, expected_raw, shape):
        self.planes, self.source, self.shape = planes, expected_raw, shape
        self.calls = 0
        elements = shape.outputs * shape.inputs
        self.data = bytes((i + plane * 31 + (i // shape.inputs) * 17) % 256
                          for plane in range(planes) for i in range(elements))
        self.scales = bytes((i * 29 + 173) % 256 for i in range(planes * 64))

    def pack(self, raw, length, n, k, planes, destination, capacity):
        self.calls += 1
        assert (raw, length, n, k, planes, capacity) == (self.source, len(self.source), self.shape.outputs,
                                                        self.shape.inputs, self.planes, len(self.data) + len(self.scales))
        c.memmove(destination, self.data + self.scales, capacity)
        return 0


class SplitTest(unittest.TestCase):
    def setUp(self):
        self.shape = PanelShape(96, 128)
        self.w = View(0, 0, 0, self.shape.bytes)
        self.weight = Weight(64, self.w)
        self.plan = Packing(self.w, self.w, self.shape)
        self.caps = {(0, 0): self.w.size, (0, 1): 4096, (0, 2): 4096}

    def step(self, rows, extra=0):
        x = View(0, 1, 0, rows * 128 * 4)
        y = View(0, 2, 64, rows * 96 * 4 + extra)
        op = Launch(0, q8_simd_v2.KERNELS[rows != 1], (self.w, x, y, 96, 128, rows, 96))
        return Step((op, Wait(0)), {(0, "out"): y})

    def compile(self, steps, terms=6, **kwargs):
        return split.compile(steps, self.caps, (self.weight,), (self.plan,), q8_simd_v2.KERNELS, terms,
                             min_k=128, min_n=64, min_weight_bytes=1024, **kwargs)

    def test_single_row_writes_home_and_bridges_one_contiguous_tail(self):
        step = self.step(1)
        (program,), caps, weights, _ = self.compile((step,))
        y = step.io[0, "out"]
        copies = [op for op in program.commands if isinstance(op, Copy)]
        self.assertEqual(len(copies), 2)
        self.assertEqual(copies[0].source, step.commands[0].arguments[1])
        self.assertEqual(copies[1].destination, replace(y, offset=y.offset + 32 * 4, size=64 * 4))
        self.assertEqual({w.view.owner: w.outputs for w in weights}, {0: 32, 1: 64})
        sums = [op for op in program.commands if isinstance(op, Launch) and op.kernel == matrix.SIX]
        self.assertEqual(sums[0].arguments[-2], replace(y, size=32 * 4))
        self.assertEqual(sums[1].arguments[-2], copies[1].source)
        self.assertFalse(any(isinstance(op, Launch) and op.kernel == matrix.SUM for op in program.commands))
        split.validate_program((program,), caps)

    def test_multirow_compact_parts_scatter_once_on_primary(self):
        step = self.step(3)
        (program,), caps, weights, _ = self.compile((step,))
        compact = [op for op in program.commands if isinstance(op, Launch) and op.kernel == matrix.SIX]
        copies = [op for op in program.commands if isinstance(op, Copy)]
        scatters = [op for op in program.commands if isinstance(op, Launch) and op.kernel == matrix.SUM]
        y = step.io[0, "out"]
        self.assertEqual([op.arguments[-1] for op in compact], [3 * 32, 3 * 64])
        self.assertEqual(len(copies), 2)
        self.assertEqual(copies[1].source, compact[1].arguments[-2])
        self.assertEqual(copies[1].destination, scatters[1].arguments[0])
        self.assertEqual(scatters[0].arguments[0], compact[0].arguments[-2])
        self.assertEqual(sum(op.source.size for op in copies), 3 * (128 + 64) * 4)
        data = {}
        first = 0
        for op in scatters:
            x1, x2, x3, x4, dst, m, n, sp, dp, terms = op.arguments
            self.assertEqual((op.owner, dst.allocation, dp, terms), (0, y.allocation, 96, 1))
            self.assertEqual((x1, x2, x3, x4), (x1,) * 4)
            self.assertEqual(x1.size, m * n * 4)
            self.assertEqual(sp, n)
            for row in range(m):
                for col in range(n):
                    position = dst.offset // 4 + row * dp + col
                    self.assertNotIn(position, data)
                    data[position] = row * 96 + first + col
            first += n
        self.assertEqual(data, {y.offset // 4 + i: i for i in range(y.size // 4)})
        split.validate_program((program,), caps)

    def test_upload_copies_each_plane_and_the_full_original_maxima(self):
        raw = bytes(i % 251 for i in range(self.shape.bytes))
        for terms, planes in ((4, 2), (6, 3)):
            with self.subTest(terms=terms):
                _, _, weights, packing = self.compile((self.step(1), self.step(3)), terms=terms)
                codec = Codec(planes, raw, self.shape)
                native = RecordingNative()
                source = BytesIO(b"\xee" * self.weight.file_offset + raw)
                uploaded = split.upload_weights(native, source, weights, packing, codec, 1023)
                self.assertEqual(uploaded, {weight.view for weight in weights})
                self.assertEqual(codec.calls, 1)
                buffers = [(w, native.read(w.view)) for w in sorted(weights, key=lambda w: w.first_output)]
                reconstructed = bytearray()
                for plane in range(planes):
                    for shard, data in buffers:
                        stride = shard.outputs * self.shape.inputs
                        reconstructed.extend(data[plane * stride:(plane + 1) * stride])
                self.assertEqual(reconstructed, codec.data)
                for shard, data in buffers:
                    self.assertEqual(data[shard.outputs * self.shape.inputs * planes:], codec.scales)

    def test_inconsistent_usage_or_bridge_budget_preserves_original(self):
        steps = (self.step(1), self.step(3, extra=64))
        for programs in (self.compile(steps), self.compile((self.step(3),), max_bridge_bytes=0)):
            schedules, caps, weights, _ = programs
            self.assertFalse(any(isinstance(w, split.SplitWeight) for w in weights))
            self.assertEqual({pd for pd, _ in caps}, {0})
            self.assertFalse(any(isinstance(op, Copy) for step in schedules for op in step.commands))


if __name__ == "__main__":
    unittest.main()
