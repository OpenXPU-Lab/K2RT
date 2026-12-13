# SPDX-License-Identifier: Apache-2.0
"""Verify that the framework consumer produces the resident runner's graph."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from compiler.v04 import encode20, encode21, group20, paired_graph15, q8_lanes, shared17, stream16
from compiler.v04.commands import Launch, View, Wait
from compiler.v04.graph20 import Graph20, PD_CAPACITY
from compiler.v04.policy20 import Policy
from compiler.v04.policy21 import Policy21
from compiler.v04.q8_panel import Packing, PanelShape
from compiler.v04.row_policy17 import RowPolicy
from examples.kl1_v04.archives import Step, Weight
from tensor.kl1_hpc_dense import scaleadd

from .projection20 import Q8_0_STREAM16, lower, lower_auto, measured_pack_savings, resident_census


REPO = Path(__file__).resolve().parents[2]
BUDGET = (PD_CAPACITY, PD_CAPACITY)


def fixture(simd, n=2048, rows=28):
    k = 2048
    shape = PanelShape(n, k)
    w, x, out = View(0, 0, 0, shape.bytes), View(0, 1, 0, rows * k * 4), View(0, 2, 0, rows * n * 4)
    prefill = Launch(0, simd.KERNELS[rows > 1], (w, x, out, n, k, rows, n))
    decode = Launch(0, simd.KERNELS[0], (w, replace(x, size=k*4), replace(out, size=n*4), n, k, 1, n))
    steps = (Step((), (prefill, Wait(0)), rows, 0, {}, {}, "prefill"),
             Step((), (decode, Wait(0)), 1, rows, {}, {}, "decode"))
    return steps, {(v.owner, v.allocation): v.size for v in (w, x, out)}, (Weight(64, w),), (Packing(w, w, shape),)


class FrameworkProjectionTest(unittest.TestCase):
    def setUp(self):
        self.simd = q8_lanes.Projection("interleave")
        self.profile = json.loads((REPO / "docs" / "research" / "rows17-three.json").read_bytes())
        self.args = fixture(self.simd)

    def lower_with(self, *args, **overrides):
        options = dict(arithmetic=Q8_0_STREAM16, row_policy=RowPolicy(self.profile), mode="both", budget=BUDGET)
        return lower(*(args or self.args), self.simd, **(options | overrides))

    def test_typed_framework_plan_matches_native_compiler_in_each_mode(self):
        for mode in ("control", "m1", "m28", "both", "auto"):
            with self.subTest(mode=mode):
                selected = self.lower_with(mode=mode)
                direct = paired_graph15.lower(*self.args, self.simd, all_panels=True, stream16=True,
                                              stream16_reuse=True, shared_weights=True,
                                              row_tile=RowPolicy(self.profile), multi_variant="three",
                                              graph20=Graph20(mode, Policy(mode, BUDGET)))
                direct, weights = shared17.compact(direct, *self.args[2:])
                self.assertEqual((selected.plan, selected.weights), (direct, weights))
                self.assertEqual(len(selected.plan.constants), 1)
                self.assertEqual(selected.fit([sum(selected.plan.capacities.values()), 0])["mode"], mode)
        candidate = self.lower_with()
        dense = candidate.plan.steps[0].commands[1]
        single = candidate.plan.steps[1].commands[1]
        self.assertEqual((dense.kernel, single.kernel), (scaleadd.PRODUCT, group20.PRODUCT))
        self.assertEqual(dense.arguments[1:3], single.arguments[1:3])
        self.assertEqual(self.lower_with(mode="control").candidate_catalog(None), ({}, {}))

    def test_weight_scale_and_arithmetic_contracts_are_independent_gates(self):
        for field, value in (("weights", "compressed-tensors.w8a8"), ("weight_scales", "per-channel.f32"),
                             ("activation", "fp16"), ("accumulation", "ordered.fp32")):
            with self.subTest(field=field):
                with self.assertRaisesRegex(ValueError, "GGML Q8_0"):
                    self.lower_with(arithmetic=replace(Q8_0_STREAM16, **{field: value}))
        paired = json.loads((REPO / "docs" / "research" / "rows17-paired.json").read_bytes())
        with self.assertRaisesRegex(ValueError, "three-digit row policy"):
            self.lower_with(row_policy=RowPolicy(paired))
        self.simd = q8_lanes.Projection("bf_il")
        with self.assertRaisesRegex(ValueError, "Q8_0 panel source kernels"):
            self.lower_with()

    def test_rejects_missing_census_and_unpinned_candidate(self):
        bound = self.lower_with(mode="m1")
        with self.assertRaisesRegex(ValueError, "exceeds projection budget"):
            bound.fit((BUDGET[0] + 1, 0))
        with self.assertRaisesRegex(ValueError, "image directory required"):
            bound.candidate_catalog(None)
        with TemporaryDirectory() as temporary:
            images = Path(temporary)
            (images / "m1").mkdir()
            (images / "m1" / "product.bin").write_bytes(b"unreviewed image")
            with self.assertRaisesRegex(ValueError, "unexpected canonical grouped M1"):
                bound.candidate_catalog(images)

    def test_auto_keeps_stream16_for_an_unmeasured_single_row_geometry(self):
        args = fixture(self.simd, n=1024, rows=1)
        bound = self.lower_with(*args, mode="auto")
        self.assertEqual(bound.candidate_catalog(None), ({}, {}))
        self.assertTrue(all(step.commands[1].kernel == stream16.PRODUCT for step in bound.plan.steps))
        with self.assertRaisesRegex(ValueError, "did not select"):
            self.lower_with(*args, mode="m1")

    def test_fast_pack_inferred_from_measured_cost_and_complete_footprint(self):
        args = fixture(self.simd, n=1024, rows=1)

        def image(size):
            data = bytes(size)
            return dict(sha256=sha256(data).hexdigest(), payload_bytes=size, pc=0), data

        images = {stream16.PACK.symbol: image(64), stream16.PRODUCT.symbol: image(64)}
        legacy = self.lower_with(*args, mode="auto")
        legacy_bytes = resident_census(legacy, images)
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)

            def auto(budget):
                return lower_auto(*args, self.simd, arithmetic=Q8_0_STREAM16, row_policy=RowPolicy(self.profile),
                                  budget=budget, images=images, candidate_directory=directory)

            without_image = auto(BUDGET)
            self.assertFalse(without_image.candidate.fast_pack)
            self.assertNotIn("--graph20-fast-pack", without_image.argv())
            (directory / "encode").mkdir()
            (directory / "encode/pack.bin").write_bytes(b"malformed")
            with self.assertRaisesRegex(ValueError, "unexpected exact single-row pack image"):
                auto(BUDGET)
            with patch.object(encode20, "catalog", return_value={encode20.PACK.symbol: image(320)}):
                fast = auto(BUDGET)
                self.assertTrue(fast.candidate.fast_pack)
                self.assertEqual(fast.candidate.resident_bytes, (legacy_bytes[0] + 256, 0))
                self.assertEqual(fast.candidate.pack_savings_ns, (2 * measured_pack_savings()[0, 64], 0))
                self.assertEqual(fast.argv()[-3:], ("--graph20-fast-pack", "--graph20-images", str(directory.resolve())))
                selected = self.lower_with(*args, mode="auto", fast_pack=True, candidate_directory=directory)
                self.assertEqual(fast.candidate.graph.plan.steps, selected.plan.steps)
                constrained = auto((legacy_bytes[0] + 255, BUDGET[1]))
                self.assertFalse(constrained.candidate.fast_pack)
                self.assertEqual(constrained.candidate.resident_bytes, legacy_bytes)
                self.assertEqual([record["fits"] for record in constrained.record()["candidates"]], [True, False])
        with self.assertRaisesRegex(ValueError, "fast pack requires"):
            self.lower_with(*args, mode="auto", fast_pack=True)

    def test_graph21_is_explicit_and_uses_the_native_policy_and_bindings(self):
        baseline = self.lower_with(mode="auto")
        self.assertNotIn("graph21", baseline.plan.graph20)
        with TemporaryDirectory() as temporary, patch.object(Graph20, "catalog", autospec=True, return_value={}) as catalog:
            directory = Path(temporary)
            for arm in ("compact", "split", "both", "auto"):
                with self.subTest(arm=arm):
                    graph = self.lower_with(mode="auto", graph21=arm, candidate_directory=directory)
                    direct = paired_graph15.lower(*self.args, self.simd, all_panels=True, stream16=True,
                                                  stream16_reuse=True, shared_weights=True,
                                                  row_tile=RowPolicy(self.profile), multi_variant="three",
                                                  graph20=Graph20("auto", Policy("auto", BUDGET), fast_pack=True,
                                                                  policy21=Policy21(arm, BUDGET)))
                    direct, weights = shared17.compact(direct, *self.args[2:])
                    self.assertEqual((graph.plan, graph.weights), (direct, weights))
                    catalog.assert_called_with(graph._backend, directory, graph.plan.graph20["providers"])
                    result = graph.fit((sum(graph.plan.capacities.values()), 0))
                    self.assertEqual(result["graph21"]["allocated"], result["policy"]["allocated"])
                    decode_packers = tuple(cmd.kernel for cmd in graph.plan.steps[1].commands[:-2])
                    self.assertEqual(decode_packers, (encode20.PACK,) if arm == "compact" else (encode21.PEAK, encode21.PACK))

    def test_graph21_rejects_implicit_or_unverified_routes(self):
        with self.assertRaisesRegex(ValueError, "W21 requires W20 auto"):
            self.lower_with(mode="auto", graph21="split")
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            with self.assertRaisesRegex(ValueError, "W21 requires W20 auto"):
                self.lower_with(mode="m1", graph21="split", candidate_directory=directory)
            with self.assertRaisesRegex(ValueError, "W21 projection limits"):
                self.lower_with(mode="auto", graph21="experimental", candidate_directory=directory)
            (directory / "split").mkdir()
            (directory / "split" / "peak.bin").write_bytes(b"unreviewed")
            args = fixture(self.simd, n=1024, rows=1)
            with self.assertRaisesRegex(ValueError, "unexpected peak KL1 executable"):
                self.lower_with(*args, mode="auto", graph21="split", candidate_directory=directory)
