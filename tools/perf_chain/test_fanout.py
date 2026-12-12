"""Execute fanout plans with independent host queue and packed-panel semantics."""

from collections import defaultdict
from dataclasses import dataclass, replace
from io import BytesIO
import unittest

import numpy as np

from compiler.v04.commands import BUFFER, Copy, Kernel, Launch, Operation, Signature, View, Wait, lower
from compiler.v04.constant_layout import expand_constants, retile
from compiler.v04.fanout import partition
from compiler.v04.q8_lanes import Projection
from compiler.v04.q8_panel import Packing, PanelShape, packed_q8_chunks
from compiler.v04.q8_simd_v2 import KERNELS


@dataclass(frozen=True)
class Weight:
    view: View
    file_offset: int


@dataclass(frozen=True)
class Step:
    commands: tuple
    io: dict


def copy_kernel(size):
    signature = Signature("fixture_copy", ("f32", "f32"), ("row-major", "row-major"))
    return Kernel(signature, "fixture_copy", (BUFFER, BUFFER), 1, 1, frozenset(), lambda _: (size, size))


def fixture(widths, k, tokens, kernels):
    source = bytearray()
    weights, packing, projection, expected = [], [], [], []
    rng = np.random.default_rng(3491)
    ncols = sum(widths)
    x = rng.integers(-4, 4, size=(tokens, k), dtype=np.int8).astype("<f4")
    external = View(0, 1, 0, x.nbytes)
    internal = replace(external, allocation=2)
    commands = [Launch(0, copy_kernel(x.nbytes), (external, internal))]
    result_offset = 0
    for width in widths:
        quantized = rng.integers(-9, 9, size=(width, k // 32, 32), dtype=np.int8)
        scales = rng.integers(1, 6, size=(width, k // 32)).astype("<f2") * np.float16(.25)
        block = np.empty((width, k // 32, 34), dtype=np.uint8)
        block[:, :, :2] = np.ascontiguousarray(scales, dtype="<f2").view("u1").reshape(width, k // 32, 2)
        block[:, :, 2:] = quantized.view("u1")
        const = View(0, 0, len(source), block.nbytes)
        source.extend(block.tobytes())
        weights.append(Weight(const, const.offset))
        packing.append(Packing(const, const, PanelShape(width, k)))
        y = View(0, 3, result_offset, tokens * width * 4)
        projection.append(Launch(0, kernels[tokens != 1], (const, internal, y, width, k, tokens, width)))
        matrix = (quantized.astype(np.float32) * scales.astype(np.float32)[:, :, None]).reshape(width, k)
        expected.append((x @ matrix.T).astype("<f4").tobytes())
        result_offset += y.size
    commands.extend(projection)
    final = View(0, 4, 0, projection[-1].arguments[2].size)
    commands.extend([Launch(0, copy_kernel(final.size), (projection[-1].arguments[2], final)), Wait(0)])
    capacities = {(0, 0): len(source), (0, 1): external.size, (0, 2): internal.size,
                  (0, 3): ncols * tokens * 4, (0, 4): final.size}
    step = Step(tuple(commands), {"x": external, "result": final})
    return step, capacities, tuple(weights), tuple(packing), bytes(source), x.tobytes(), projection, expected


def simulate(commands, capacities, weights, packing, source, external, x, layout=None, fill=0):
    arenas = {key: bytearray([fill]) * size for key, size in capacities.items()}
    pending = defaultdict(list)
    two_queues = False
    copies = []

    def storage(view):
        return memoryview(arenas[view.owner, view.allocation])[view.offset:view.offset + view.size]

    storage(external)[:] = x
    known = {w.view: w.file_offset for w in weights}
    for p in packing:
        target = storage(p.destination)
        panel_layout = layout[int(p.narrow)] if isinstance(layout, tuple) else layout
        for offset, raw in packed_q8_chunks(BytesIO(source), known[p.source], p.shape, 1 << 10):
            if panel_layout:
                raw = panel_layout.pack(raw, p.shape)
                offset = offset * p.destination.size // p.shape.bytes
            target[offset:offset + len(raw)] = raw

    def launch(cmd):
        if cmd.kernel.symbol == "fixture_copy":
            src, dst = cmd.arguments
            storage(dst)[:] = storage(src)
            return
        w, x, y, n, k, t, stride = cmd.arguments
        packed = np.frombuffer(storage(w), dtype=np.uint8)
        kernel_layout = next(p for p in layout if cmd.kernel in p.KERNELS) if isinstance(layout, tuple) else layout
        if kernel_layout:
            group = kernel_layout.group
            block_bytes = 66 if kernel_layout.bfcode else 34
            blocks = packed.reshape(n // group, k // 128, 4, block_bytes * group)
            sf16 = np.ascontiguousarray(blocks[..., :2 * group]).view("<f2")
            coeff = blocks[..., 2 * group:]
            if kernel_layout.bfcode:
                coeff = (np.ascontiguousarray(coeff).view("<u2").astype("<u4") << 16).view("<f4")
            else:
                coeff = coeff.view(np.int8)
            coeff = coeff.reshape(n // group, k // 128, 4, 32, group)
            scales = sf16.transpose(0, 3, 1, 2).reshape(n, k // 32, 1)
            quants = coeff.transpose(0, 4, 1, 2, 3).reshape(n, k // 32, 32)
        else:
            ordered = packed.reshape(n // 32, k // 128, 32, 4, 34).transpose(0, 2, 1, 3, 4)
            ordered = np.ascontiguousarray(ordered).reshape(n, k // 32, 34)
            scales = np.ascontiguousarray(ordered[:, :, :2]).view("<f2").reshape(n, k // 32, 1)
            quants = ordered[:, :, 2:].view(np.int8)
        matrix = (quants.astype(np.float32) * scales.astype(np.float32)).reshape(n, k)
        activated = np.frombuffer(storage(x), dtype="<f4").reshape(t, k)
        result = activated @ matrix.T
        for row in range(t):
            out = np.frombuffer(storage(y), dtype="<f4", count=n, offset=row * stride * 4)
            out[:] = result[row]

    for cmd in commands:
        if isinstance(cmd, Launch):
            pending[cmd.owner].append(cmd)
            two_queues |= sum(bool(q) for q in pending.values()) == 2
        elif isinstance(cmd, Wait):
            for job in pending.pop(cmd.owner):
                launch(job)
        elif isinstance(cmd, Copy):
            if pending:
                raise AssertionError("cross-domain transfer with pending producer")
            storage(cmd.destination)[:] = storage(cmd.source)
            copies.append(cmd)
    if pending:
        raise AssertionError("active queue at return")
    return storage, two_queues, copies


class FanoutTests(unittest.TestCase):
    def verify_case(self, widths, k, tokens, mode, budget, layout=None):
        kernels = layout.KERNELS if layout else KERNELS
        step, capacities, weights, packing, source, x, original, expected = fixture(widths, k, tokens, kernels)
        (lowered,), caps, placed, panels = partition((step,), capacities, weights, packing, kernels, budget, mode=mode)
        result, concurrent, copy_operations = simulate(lowered.commands, caps, placed, panels, source, step.io["x"], x, layout)
        for expected_bytes, operation in zip(expected, original, strict=True):
            self.assertEqual(bytes(result(operation.arguments[2])), expected_bytes)
        self.assertEqual(bytes(result(lowered.io["result"])), expected[-1])
        self.assertEqual(concurrent, mode != "serial")
        self.assertEqual(sum(w.view.size for w in placed), sum(w.view.size for w in weights))
        self.assertEqual(sum(c.source.owner == 0 for c in copy_operations), 1)
        return lowered.commands, copy_operations

    def test_nonuniform_siblings_cross_token_and_inner_shapes(self):
        widths = (32, 96, 64)
        for tokens, k in ((1, 128), (2, 256), (5, 384), (28, 128)):
            for mode in ("serial", "parallel", "fuse"):
                with self.subTest(tokens=tokens, inner=k, mode=mode):
                    commands, copies = self.verify_case(widths, k, tokens, mode, 1 << 22)
                    remote_launches = sum(isinstance(c, Launch) and c.owner == 1 for c in commands)
                    self.assertEqual(remote_launches, 1 if mode == "fuse" else 2)
                    self.assertEqual(len(copies), 1 + 2 * (tokens if mode == "fuse" else 1))

    def test_fusion_budget_fallback_preserves_outputs(self):
        commands, copies = self.verify_case((32, 96, 64), 128, 5, "fuse", 96 * 128 * 5)
        self.assertEqual(sum(isinstance(c, Launch) and c.owner == 1 for c in commands), 2)
        self.assertEqual(len(copies), 3)

    def test_decode_projection_splits_odd_number_of_groups(self):
        commands, _ = self.verify_case((4128,), 128, 1, "parallel", 1 << 22)
        widths = [c.arguments[3] for c in commands if isinstance(c, Launch) and c.kernel in KERNELS]
        self.assertEqual(widths, [2080, 2048])

    def test_new_pack_layouts_with_fanout_and_multiple_k_tiles(self):
        for layout in map(Projection, ("lane", "narrow", "interleave", "narrow_il")):
            for mode in ("serial", "parallel", "fuse"):
                for widths, k, t in (((32, 96, 64), 384, 5), ((4128,), 256, 1)):
                    with self.subTest(layout=layout.LAYOUT, mode=mode, tokens=t):
                        self.verify_case(widths, k, t, mode, 1 << 23, layout)

    def test_expanded_bfcode_split_and_fused_multichunk(self):
        compact = Projection("interleave")
        for name in ("bfcode", "bf_il"):
            layout = Projection(name)
            for widths, k, t in (((32, 96, 64), 384, 5), ((4128,), 256, 1)):
                with self.subTest(layout=name, tokens=t):
                    step, caps, weights, packs, source, x, originals, expected = fixture(widths, k, t, compact.KERNELS)
                    placed, caps, weights, packs = partition((step,), caps, weights, packs, compact.KERNELS, 1 << 23, mode="fuse")
                    expanded, caps, wide_weights, wide_packs = expand_constants(placed, caps, weights, packs, compact, layout)
                    self.assertEqual([w.file_offset for w in wide_weights], [w.file_offset for w in weights])
                    self.assertEqual([w.view.size for w in wide_weights], [w.view.size // 34 * 66 for w in weights])
                    storage, _, _ = simulate(expanded[0].commands, caps, wide_weights, wide_packs, source, step.io["x"], x, layout)
                    for want, operation in zip(expected, originals, strict=True):
                        self.assertEqual(bytes(storage(operation.arguments[2])), want)

    def test_expansion_rejects_partial_alias(self):
        compact = Projection("interleave")
        layout = Projection("bf_il")
        step, caps, weights, packs, _, _, _, _ = fixture((32, 96, 64), 256, 5, compact.KERNELS)
        (placed,), caps, weights, packs = partition((step,), caps, weights, packs, compact.KERNELS, 1 << 23, mode="fuse")
        commands = list(placed.commands)
        i, op = next((i, op) for i, op in enumerate(commands) if isinstance(op, Launch) and op.kernel in compact.KERNELS)
        w, *args = op.arguments
        commands[i] = replace(op, arguments=(replace(w, offset=w.offset + 64, size=w.size - 64), *args))
        forged = replace(placed, commands=tuple(commands))
        with self.assertRaisesRegex(ValueError, "incomplete fused weight"):
            expand_constants((forged,), caps, weights, packs, compact, layout)

    def test_bf_il_direct_row_and_token_tiles_keep_output_pitch(self):
        layout = Projection("bf_il")
        step, caps, original, packing, source, data, launches, expected = fixture((96,), 256, 5, KERNELS)
        original_weight, = original
        compact_panel, = packing
        w = replace(original_weight.view, size=original_weight.view.size // 34 * 66)
        packing = (replace(compact_panel, source=w, destination=w),)
        caps[0, w.allocation] = w.size
        external = step.io["x"]
        y = launches[0].arguments[2]
        operation = Operation(0, layout.PANEL, (w, external, y, 96, 256, 5))
        tiles = layout.specialize_projection(operation, 32 * 256 * 2)
        commands = lower(tiles, layout.KERNELS, caps, {0: layout.FEATURES})
        self.assertGreater(len(tiles), 1)
        self.assertTrue(all(tile.arguments[-1] == 96 for tile in tiles))
        storage, _, _ = simulate(commands, caps, (replace(original_weight, view=w),), packing, source, external, data, layout)
        self.assertEqual(bytes(storage(y)), expected[0])

    def test_tile_row_gathers_keep_full_pitch_and_guards(self):
        wide, narrow = Projection("interleave"), Projection("narrow_il")
        for n, k, t in ((2048, 384, 3), (2112, 256, 5), (4096, 128, 2)):
            with self.subTest(width=n, inner=k, tokens=t):
                step, caps, weights, packs, source, x, (project,), (expected,) = fixture((n,), k, t, wide.KERNELS)
                w, internal, y, *_ = project.arguments
                y = replace(y, offset=64)
                caps[0, y.allocation] = y.size + 128
                commands = (step.commands[0], replace(project, arguments=(w, internal, y, n, k, t, n)),
                            replace(step.commands[2], arguments=(y, step.io["result"])), Wait(0))
                (placed,), caps, weights, packs = partition((replace(step, commands=commands),), caps, weights, packs,
                                                           wide.KERNELS, 1 << 26, mode="tile")
                storage, queued_together, copies = simulate(placed.commands, caps, weights, packs, source,
                                                            step.io["x"], x, wide, fill=0xA5)
                self.assertTrue(queued_together)
                self.assertEqual(bytes(storage(y)), expected)
                self.assertEqual(bytes(storage(placed.io["result"])), expected)
                self.assertEqual(bytes(storage(replace(y, offset=0, size=64))), b"\xa5" * 64)
                self.assertEqual(bytes(storage(replace(y, offset=y.offset + y.size, size=64))), b"\xa5" * 64)
                local, remote = (job for job in placed.commands if isinstance(job, Launch) and job.kernel in wide.KERNELS)
                self.assertEqual(local.arguments[-1], n)
                self.assertEqual(local.arguments[2].size, ((t - 1) * n + n // 2) * 4)
                self.assertEqual(remote.arguments[-1], n // 2)
                self.assertEqual(len(copies), t + 1)
                for row, copy in enumerate(copies[1:]):
                    self.assertEqual(copy.destination.offset, y.offset + (row * n + n // 2) * 4)
                    self.assertEqual(copy.source.offset, remote.arguments[2].offset + row * (n // 2) * 4)
                    self.assertEqual(copy.source.size, (n // 2) * 4)
                (retiled,), updated = retile((placed,), caps, packs, wide, narrow)
                self.assertEqual([p.narrow for p in updated], [n == 2048] * 2)
                after, _, retiled_copies = simulate(retiled.commands, caps, weights, updated, source,
                                                    step.io["x"], x, (wide, narrow), fill=0xA5)
                self.assertEqual(retiled_copies, copies)
                self.assertEqual(bytes(after(y)), expected)
                self.assertEqual(bytes(after(replace(y, offset=0, size=64))), b"\xa5" * 64)
                self.assertEqual(bytes(after(replace(y, offset=y.offset + y.size, size=64))), b"\xa5" * 64)

    def test_tile_inconsistent_residency_across_single_and_sibling_cases_rejected(self):
        n = 2048
        step, caps, weights, packs, _, _, _, _ = fixture((n, 32), 128, 3, KERNELS)
        seed, first, second, read, tail = step.commands
        separated = replace(step, commands=(seed, first, seed, second, read, tail))
        with self.assertRaisesRegex(ValueError, "inconsistent residency"):
            partition((separated, step), caps, weights, packs, KERNELS, 1 << 26, mode="tile")

    def test_tile_refuses_prepartitioned_output_view(self):
        step, caps, weights, packs, _, _, _, _ = fixture((2048,), 128, 3, KERNELS)
        seed, op, read, tail = step.commands
        w, x, y, n, k, t, _ = op.arguments
        pitch = n + 32
        y = replace(y, size=((t - 1) * pitch + n) * 4)
        caps[0, y.allocation] = y.size
        invalid = replace(step, commands=(seed, replace(op, arguments=(w, x, y, n, k, t, pitch)), read, tail))
        with self.assertRaisesRegex(ValueError, "subset or tiled constant"):
            partition((invalid,), caps, weights, packs, KERNELS, 1 << 26, mode="tile")

    def test_retile_threshold_uses_combined_fused_width(self):
        wide, narrow = Projection("interleave"), Projection("narrow_il")
        for widths, expected_small in (((320, 480, 544), True), ((320, 512, 544), False)):
            with self.subTest(widths=widths):
                step, caps, weights, packs, source, x, originals, expected = fixture(widths, 384, 5, wide.KERNELS)
                placed, caps, weights, packs = partition((step,), caps, weights, packs, wide.KERNELS, 1 << 26, mode="tile")
                (mixed,), revised = retile(placed, caps, packs, wide, narrow)
                self.assertEqual([(p.source, p.destination, p.shape) for p in revised],
                                 [(p.source, p.destination, p.shape) for p in packs])
                self.assertEqual([p.narrow for p in revised if p.destination.owner == 1], [expected_small] * 2)
                peer, = [job for job in mixed.commands if isinstance(job, Launch) and job.owner == 1]
                self.assertIn(peer.kernel, (narrow if expected_small else wide).KERNELS)
                storage, _, _ = simulate(mixed.commands, caps, weights, revised, source, step.io["x"], x, (wide, narrow))
                for wanted, original in zip(expected, originals, strict=True):
                    self.assertEqual(bytes(storage(original.arguments[2])), wanted)

    def test_retile_rejects_partial_and_inconsistent_uses(self):
        wide, narrow = Projection("interleave"), Projection("narrow_il")
        step, caps, _, packs, _, _, (a, b), _ = fixture((512, 544), 256, 3, wide.KERNELS)
        w, x, y, n, k, t, pitch = a.arguments
        partial = replace(a, arguments=(replace(w, offset=w.offset + 64, size=w.size - 64), x, y, n, k, t, pitch))
        with self.assertRaisesRegex(ValueError, "mixed or partial tile layout"):
            retile((replace(step, commands=(partial, Wait(0))),), caps, packs, wide, narrow)
        fused_n = n + b.arguments[3]
        fused = replace(a, arguments=(replace(w, size=w.size + b.arguments[0].size), x,
                                     replace(y, size=fused_n*t*4), fused_n, k, t, fused_n))
        with self.assertRaisesRegex(ValueError, "mixed or partial tile layout"):
            retile((step, replace(step, commands=(fused, Wait(0)))), caps, packs, wide, narrow)

    def test_unused_and_foreign_constant_aliases(self):
        wide, narrow = Projection("interleave"), Projection("narrow_il")
        step, caps, _, packs, _, _, (a, b), _ = fixture((512,544),256,3,wide.KERNELS)
        with self.assertRaisesRegex(ValueError,"unused packed constant"):
            retile((replace(step, commands=(a, Wait(0))),),caps,packs,wide,narrow)
        with self.assertRaisesRegex(ValueError,"unexpected packed constant alias"):
            foreign = replace(a,kernel=narrow.KERNELS[1])
            retile((replace(step, commands=(a, b, foreign, Wait(0))),),caps,packs,wide,narrow)

    def test_retile_requires_compact_pair(self):
        with self.assertRaisesRegex(ValueError, "two compact profiles"):
            retile((), {}, (), Projection("bf_il"), Projection("narrow_il"))

    def test_inconsistent_residency_rejected(self):
        step, capacities, weights, packing, _, _, _, _ = fixture((32, 64), 128, 2, KERNELS)
        swapped = replace(step, commands=(step.commands[0], step.commands[2], step.commands[1], *step.commands[3:]))
        with self.assertRaisesRegex(ValueError, "inconsistent residency"):
            partition((step, swapped), capacities, weights, packing, KERNELS, 1 << 22)

    def test_early_fence_rejected(self):
        step, capacities, weights, packing, _, _, _, _ = fixture((32, 64), 128, 2, KERNELS)
        invalid = replace(step, commands=(step.commands[0], Wait(0), *step.commands[1:]))
        with self.assertRaisesRegex(ValueError, "single tail fence"):
            partition((invalid,), capacities, weights, packing, KERNELS, 1 << 22)

    def test_constant_cannot_be_graph_io(self):
        step, capacities, weights, packing, _, _, _, _ = fixture((32, 64), 128, 2, KERNELS)
        invalid = replace(step, io={"rogue": weights[0].view})
        with self.assertRaisesRegex(ValueError, "immutable arena contains graph IO"):
            partition((invalid,), capacities, weights, packing, KERNELS, 1 << 22)


if __name__ == "__main__":
    unittest.main()
