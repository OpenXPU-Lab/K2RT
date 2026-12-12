# SPDX-License-Identifier: Apache-2.0
"""Verify application batch layout and attention boundaries without a device."""

from collections import Counter
from itertools import product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest import TestCase, main
from unittest.mock import patch

from compiler.v04.commands import Launch, Wait

from .graph import build
from .test_graph import RecordingProgram, seal_fixture


class RecordingBatch(RecordingProgram):
    def __init__(self, owner):
        super().__init__(owner)
        self.lengths = {}

    def input(self, rows):
        x = super().input(rows)
        self.lengths[x] = rows
        return x

    def rows(self, x, *args, **kwargs):
        y, a = super().rows(x, *args, **kwargs)
        self.lengths[y] = self.lengths[a] = self.lengths[x]
        return y, a

    def project(self, a, weights):
        y = super().project(a, weights)
        self.lengths[y] = self.lengths[a]
        self.calls.append(("projection_rows", self.lengths[y]))
        return y

    def slice(self, x, first, count):
        assert first + count <= self.lengths[x]
        y = super().slice(x, first, count)
        self.lengths[y] = count
        return y

    def attend(self, q, k, v, **kwargs):
        assert self.lengths[q] == self.lengths[k] == self.lengths[v] == 8
        y = super().attend(q, k, v, **kwargs)
        self.lengths[y] = self.lengths[q]
        return y

    def qkv(self, qkv, *, causal, sequence=None):
        y = f"attention{len(self.calls)}"
        self.calls.append(("qkv", qkv, causal, sequence, y))
        self.lengths[y] = self.lengths[qkv]
        return y

    def join_rows(self, parts):
        y = f"joined{len(self.calls)}"
        self.calls.append(("join", parts, y))
        self.lengths[y] = sum(self.lengths[part] for part in parts)
        return y


class BatchTest(TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.folder = Path(d.name)

    def recording(self, **kwargs):
        stub = ModuleType("compiler.v04.program")
        stub.Program = RecordingBatch
        with patch.dict(sys.modules, {stub.__name__: stub}):
            return build(self.folder, 0, **kwargs)

    def test_batch_projects_all_rows_and_attends_to_one_image_at_a_time(self):
        seal_fixture(self.folder, "transformer2")
        for batch, fused, crop in product((2, 4), (False, True), (False, True)):
            with self.subTest(batch=batch, fused=fused, crop=crop):
                plan = self.recording(batch=batch, fused=fused, crop=crop)
                self.assertEqual(plan[1], ("input", batch * 8))
                projections = [c for c in plan if c[0] == "projection_rows"]
                self.assertEqual(projections, [("projection_rows", batch * 8)] * (9 if fused else 13))
                attention = [c for c in plan if c[0] == ("qkv" if fused else "attend")]
                self.assertEqual(len(attention), 2 * batch)
                slices = {c[-1]: c[2:4] for c in plan if c[0] == "slice"}
                joins = [c for c in plan if c[0] == "join"]
                self.assertEqual(len(joins), 2)
                for block, joined in enumerate(joins):
                    calls = attention[block * batch:(block + 1) * batch]
                    self.assertEqual(joined[1], tuple(c[-1] for c in calls))
                    for i, call in enumerate(calls):
                        args = call[1:2] if fused else call[1:4]
                        self.assertEqual([slices[a] for a in args], [(i * 8, 8)] * len(args))
                self.assertEqual(plan[-1][2], dict(first=0, count=batch, width=10, stride=8, crop=crop, reuse=True))

    def test_grouped_qkv_passes_sequence_length_without_slicing(self):
        seal_fixture(self.folder, "transformer2")
        plan = self.recording(batch=4, fused=True, grouped=True)
        self.assertEqual([c[3] for c in plan if c[0] == "qkv"], [8, 8])
        self.assertFalse(any(c[0] in {"slice", "join", "attend"} for c in plan))

    def test_single_batch_keeps_original_call_shape(self):
        for network in ("transformer1", "vision"):
            seal_fixture(self.folder, network)
            self.assertEqual(self.recording(), self.recording(batch=1, grouped=False))

    def test_rejects_unsupported_batch_or_grouping(self):
        seal_fixture(self.folder, "transformer1")
        for options in (dict(batch=0), dict(batch=True), dict(batch=3), dict(grouped=True, batch=4)):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, "batch"):
                self.recording(**options)
        seal_fixture(self.folder, "vision")
        with self.assertRaisesRegex(ValueError, "one or two interleaved images"):
            self.recording(batch=4)

    def test_vision_pair_uses_one_projection_and_spatial_major_halves(self):
        seal_fixture(self.folder, "vision")
        plan = self.recording(batch=2)
        self.assertEqual(plan[1], ("input", 32))
        self.assertEqual([c for c in plan if c[0] == "projection_rows"], [("projection_rows", 32)] * 3)
        slices = [c[2:4] for c in plan if c[0] == "slice"]
        self.assertEqual(slices, [span for half in (16, 8, 4, 2) for span in ((half, half), (0, half))])
        self.assertEqual(plan[-1][2], dict(first=0, count=2, width=10, crop=True, reuse=True))

    def test_real_transformer_plans_keep_one_owner_and_terminal_wait(self):
        for network, blocks in (("transformer1", 1), ("transformer2", 2)):
            seal_fixture(self.folder, network)
            for batch, pd, variant, reuse, crop in product((2, 4), (0, 1), ("direct", "fused", "grouped"),
                                                            (False, True), (False, True)):
                fused, grouped = variant != "direct", variant == "grouped"
                plan = build(self.folder, pd, batch=batch, fused=fused, grouped=grouped, crop=crop, reuse=reuse)
                launches = [cmd for cmd in plan.commands if isinstance(cmd, Launch)]
                counts = Counter(cmd.kernel.symbol for cmd in launches)
                self.assertEqual(plan.input.size, batch * 8 * 512)
                self.assertEqual(plan.output.size, (batch * 40 + 63) // 64 * 64 if crop else batch * 8 * 512)
                self.assertEqual(counts["k2rt_block8"], blocks * (4 if fused else 6) + 1)
                symbol = {"direct": "k2rt_attention12", "fused": "k2rt_qkv12", "grouped": "k2rt_group12"}[variant]
                expected = [(8, batch if grouped else 1, 0)] * (blocks if grouped else blocks * batch)
                self.assertEqual([c.arguments[-3:] for c in launches if c.kernel.symbol == symbol], expected)
                self.assertEqual(counts["k2rt_strided12"], int(crop))
                self.assertEqual(plan.selection, (0, batch, 10, crop, 8))
                self.assertEqual({cmd.owner for cmd in launches}, {pd})
                self.assertEqual([cmd for cmd in plan.commands if isinstance(cmd, Wait)], [Wait(pd)])

    def test_real_vision_pair_preserves_projection_and_pool_launch_count(self):
        seal_fixture(self.folder, "vision")
        for pd, crop, reuse in product((0, 1), (False, True), (False, True)):
            plan = build(self.folder, pd, batch=2, crop=crop, reuse=reuse)
            launched = Counter(cmd.kernel.symbol for cmd in plan.commands if isinstance(cmd, Launch))
            self.assertEqual(launched, Counter(k2rt_rows12=7, k2rt_block8=3, k2rt_gather12=int(crop)))
            self.assertEqual(plan.input.size, 32 * 512)
            self.assertEqual(plan.output.size, 128 if crop else 1024)
            self.assertEqual(plan.selection, (0, 2, 10, crop, 1))
            self.assertEqual(plan.commands[-1], Wait(pd))


if __name__ == "__main__":
    main()
