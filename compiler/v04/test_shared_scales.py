"""Host regressions for partitioning already globally encoded matrix weights."""

import ctypes as c
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from . import chunk_stack, fanout, matrix, q8_lanes, split, stacked
from .commands import Copy, Launch, View, Wait
from .q8_panel import Packing, PanelShape
from .test_split import Step, Weight


KERNELS = q8_lanes.Projection("interleave").KERNELS
SCALES = 192
LIMIT = 997


def graph(n, k, extra=0):
    widths = (n, extra) if extra else (n,)
    commands, weights, packing, caps, io = [], [], [], {}, {}
    offset = 64
    for i, width in enumerate(widths):
        shape = PanelShape(width, k)
        w = View(0, 0, offset, shape.bytes)
        x = View(0, 1 + 2 * i, 64, 4 * k)
        y = View(0, 2 + 2 * i, 64, 4 * width)
        caps[0, x.allocation] = x.offset + x.size
        caps[0, y.allocation] = y.offset + y.size
        commands.append(Launch(0, KERNELS[0], (w, x, y, width, k, 1, width)))
        weights.append(Weight(offset + 192, w))
        packing.append(Packing(w, w, shape))
        io[0, f"out-{i}"] = y
        offset += w.size
    caps[0, 0] = offset
    return (Step((*commands, Wait(0)), io),), caps, tuple(weights), tuple(packing)


def partition(program, shared=True):
    return fanout.partition(*program, KERNELS, 1 << 29, shared_scales=shared)


def compile_matrix(program):
    return matrix.compile_matrix(*program, KERNELS, 6)


def commands(step, kind):
    return tuple(command for command in step.commands if isinstance(command, kind))


def compact_home(step, shard):
    # A compact M1 consumer can legally use the shard width as its pitch.
    return replace(step, commands=tuple(
        replace(op, arguments=(*op.arguments[:-1], shard.outputs))
        if isinstance(op, Launch) and op.arguments[0] == shard.view else op
        for op in step.commands
    ))


class SharedScalePlacement(unittest.TestCase):
    def test_fanout_assigns_one_source_identity_and_excludes_second_split(self):
        original = graph(4128, 128)
        steps, caps, weights, packing = partition(original)
        first, second = weights
        source, = original[2]
        self.assertEqual(weights, (
            split.SplitWeight(source.file_offset, first.view, source.view, PanelShape(4128, 128), 0, 2080),
            split.SplitWeight(source.file_offset, second.view, source.view, PanelShape(4128, 128), 2080, 2048),
        ))
        self.assertEqual([w.view.owner for w in weights], [0, 1])
        _, _, ordinary, _ = partition(original, shared=False)
        self.assertEqual(ordinary, (Weight(source.file_offset, first.view),
                                    Weight(source.file_offset + first.view.size, second.view)))
        self.assertEqual(len(commands(steps[0], Copy)), 2)
        steps = (compact_home(steps[0], first),)
        # Remove the metadata only for the probe. This proves that the type
        # guard is needed even though the shard meets the geometry selector.
        eligible = split.select_shards(steps, caps, {w.view: Weight(w.file_offset, w.view) for w in weights},
                                       {p.source: p for p in packing}, KERNELS, 0, 128, 64, 1, None, 3)
        self.assertIn(first.view, eligible)
        self.assertEqual(split.compile(steps, caps, weights, packing, KERNELS, 6,
                                       min_k=128, min_n=64, min_weight_bytes=1),
                         compile_matrix((steps, caps, weights, packing)))

    def test_an_unsharded_neighbor_can_still_split_without_resplitting_the_head(self):
        original = graph(4128, 128, extra=256)
        (step,), caps, weights, packing = partition(original)
        first = weights[0]
        step = compact_home(step, first)
        head = original[2][0].view
        neighbor = weights[-1].view
        placed = commands(step, Copy)
        neighbor_cost = next(op.arguments[1].size for op in commands(step, Launch) if op.arguments[0] == neighbor)
        neighbor_cost += 128 * 4
        head_cost = 128 * 4 + (first.outputs - first.outputs // 64 * 32) * 4
        # This budget fits the head's hypothetical extra split by itself,
        # but the existing shard must leave the budget for the neighbor.
        for budget in (None, neighbor_cost, head_cost + 64, neighbor_cost - 1):
            with self.subTest(budget=budget):
                steps, _, result, _ = split.compile((step,), caps, weights, packing, KERNELS, 6,
                                                     min_k=128, min_n=64, min_weight_bytes=1,
                                                     max_bridge_bytes=budget)
                pieces = {view: sorted((w.first_output, w.outputs, w.view.owner)
                                       for w in result if isinstance(w, split.SplitWeight) and w.original == view)
                          for view in (head, neighbor)}
                allowed = budget != neighbor_cost - 1
                self.assertEqual(pieces, {head: [(0, 2080, 0), (2080, 2048, 1)],
                                          neighbor: [(0, 128, 0), (128, 128, 1)] if allowed else []})
                lowered = commands(steps[0], Copy)
                self.assertEqual(lowered[:2], placed)
                self.assertEqual(len(lowered), 4 if allowed else 2)

    def test_wide_head_combines_global_shards_with_two_chunks_per_owner(self):
        placed = partition(graph(130560, 2048, extra=256))
        matrix_steps, caps, weights, _ = compile_matrix(placed)
        shard_views = {w.view for w in weights if isinstance(w, split.SplitWeight)}
        self.assertEqual(len(shard_views), 2)
        stacked_steps, caps = stacked.transform(matrix_steps, caps, 9)
        self.assertEqual(chunk_stack.transform(stacked_steps, caps, 9, excluded_weights=shard_views),
                         (stacked_steps, caps, {}))
        (result,), _, layouts = chunk_stack.transform(stacked_steps, caps, 9)
        self.assertEqual(set(layouts), shard_views)
        self.assertEqual(commands(result, Copy), commands(placed[0][0], Copy))
        for view in shard_views:
            layout = layouts[view]
            self.assertEqual((layout.outputs, layout.channels_per_chunk, layout.data.size),
                             (65280, 32640, 3 * 65280 * 2048))
            offset = layout.data.offset + layout.data.size
            reducers = [op for op in commands(result, Launch)
                        if op.kernel == stacked.REDUCE and op.arguments[2].allocation == view.allocation
                        and op.arguments[2].offset == offset and op.owner == view.owner]
            self.assertEqual(len(reducers), 2)
            self.assertEqual([op.arguments[2] for op in reducers], [replace(view, offset=offset, size=SCALES)] * 2)
            first, second = [op.arguments[3] for op in reducers]
            self.assertEqual(replace(first, offset=first.offset + first.size), second)


class ReadTrace(BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.reads = []

    def read(self, size=-1):
        self.reads.append((self.tell(), size))
        return super().read(size)


class HostUploads:
    session = object()

    def __init__(self, library, weights):
        self.lib = library
        self.buffers = {w.view: bytearray(w.view.size) for w in weights}
        self.ranges = {view: [] for view in self.buffers}

    def location(self, view):
        return view.owner, view.allocation, view.offset

    def call(self, name, session, owner, slot, offset, address, count):
        assert name == "upload" and session is self.session and 0 < count <= LIMIT
        view, = (v for v in self.buffers if (v.owner, v.allocation) == (owner, slot)
                 and v.offset <= offset and offset + count <= v.offset + v.size)
        begin = offset - view.offset
        self.buffers[view][begin:begin + count] = c.string_at(address, count)
        self.ranges[view].append((begin, begin + count))

    def complete(self, view):
        end = 0
        for begin, next_end in sorted(self.ranges[view]):
            assert begin == end
            end = next_end
        assert end == view.size
        return bytes(self.buffers[view])


def q8_fixture(n, k, split_at):
    import numpy as np

    rng = np.random.default_rng(381811)
    blocks = np.empty((n, k // 32, 34), dtype="u1")
    maxima = rng.uniform(0.02, 0.5, size=blocks.shape[:2]).astype("<f2")
    maxima[:split_at] *= np.float16(0.0625)
    blocks[:, :, :2] = maxima.view("u1").reshape(n, k // 32, 2)
    blocks[:, :, 2:] = rng.integers(-99, 100, size=(n, k // 32, 32), dtype="i1").view("u1")
    return blocks.tobytes()


def read_planes(block, n, k, chunk):
    import numpy as np

    physical = np.frombuffer(block[:-SCALES], dtype="i1")
    if chunk:
        return physical.reshape(n // chunk, 3, chunk, k).transpose(1, 0, 2, 3).reshape(3, n, k)
    return physical.reshape(3, n, k)


def ordered_projection(planes, scale_bytes):
    import numpy as np

    k = planes.shape[-1]
    rng = np.random.default_rng(78139)
    left = rng.integers(-71, 72, size=(3, k), dtype="i4")
    step_a = np.array([1.13, 0.00326, 0.00000989], dtype="f4") / np.float32(127)
    step_w = np.frombuffer(scale_bytes, dtype="<f4").reshape(3, 16)[:, 0] / np.float32(127)
    result = None
    for a, w in ((0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (2, 0), (1, 2), (2, 1), (2, 2)):
        integer = np.einsum("nk,k->n", planes[w], left[a], dtype="i4")
        term = integer.astype("f4") * (step_a[a] * step_w[w])
        result = term if result is None else result + term
    return result.tobytes()


@unittest.skipUnless(shutil.which("c++"), "host C++ compiler needed for the production matrix codec")
class SharedScaleNumerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        lib = Path(temp.name) / "libshared-scales-fixture.so"
        source = Path(__file__).resolve().parents[2] / "tensor" / "kl1_matrix"
        subprocess.run(["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                        "-I" + str(source), "-fPIC", "-shared", str(source / "triple_c.cpp"),
                        "-x", "c++", "-", "-Wl,-z,defs", "-o", str(lib)],
                       input='#include "matrix_c.h"\n'
                             'extern "C" int kl1m_run(void *, void *, uint32_t, uint32_t, uint32_t, uint32_t,'
                             ' void *const[16]) { return -6; }\n',
                       text=True, check=True)
        cls.library = c.CDLL(str(lib))

    def upload(self, compiled, image, chunks=()):
        from examples.kl1_v04 import run
        from examples.kl1_v04.matrix_codec import MatrixCodec

        _, _, weights, packs = compiled
        native = HostUploads(self.library, weights)
        codec = MatrixCodec(native, 6, chunks)
        codec.pack = Mock(wraps=codec.pack)
        stream = ReadTrace(image)
        with patch.object(run, "CHUNK", LIMIT):
            run.upload_weights(native, stream, weights, packs, codec={False: codec})
        self.assertEqual(codec.pack.call_count, len(stream.reads))
        return [native.complete(w.view) for w in weights], stream.reads

    def test_split_upload_and_chunking_preserve_codes_maxima_and_ordered_result(self):
        import numpy as np

        n, k, boundary = 4128, 128, 2080
        original = graph(n, k)
        source, = original[2]
        raw = q8_fixture(n, k, boundary)
        image = b"\xee" * source.file_offset + raw
        ((full,), reads) = self.upload(compile_matrix(original), image)
        self.assertEqual(reads, [(source.file_offset, len(raw))])
        scales = full[-SCALES:]
        global_planes = read_planes(full, n, k, None)
        expected = ordered_projection(global_planes, scales)
        ordinary = compile_matrix(partition(original, shared=False))
        pieces, reads = self.upload(ordinary, image)
        self.assertEqual(reads, [(w.file_offset, p.shape.bytes)
                                 for w, p in zip(ordinary[2], ordinary[3], strict=True)])
        self.assertNotEqual(pieces[0][-SCALES:], scales)
        self.assertNotEqual(ordered_projection(read_planes(pieces[0], boundary, k, None), pieces[0][-SCALES:]),
                            expected[:boundary * 4])

        compiled = compile_matrix(partition(original))
        shards = compiled[2]
        for selections in ((), (1,), (0, 1)):
            with self.subTest(chunked_owners=selections):
                layouts = tuple((vars(w.view), w.outputs, 32, vars(replace(w.view, size=w.view.size - SCALES)))
                                for w in shards if w.view.owner in selections)
                pieces, reads = self.upload(compiled, image, layouts)
                self.assertEqual(reads, [(source.file_offset, len(raw))])
                outputs = []
                for w, block in zip(shards, pieces, strict=True):
                    self.assertEqual(block[-SCALES:], scales)
                    planes = read_planes(block, w.outputs, k, 32 if w.view.owner in selections else None)
                    np.testing.assert_array_equal(planes, global_planes[:, w.first_output:w.first_output + w.outputs])
                    outputs.append(ordered_projection(planes, block[-SCALES:]))
                self.assertEqual(b"".join(outputs), expected)


if __name__ == "__main__":
    unittest.main()
