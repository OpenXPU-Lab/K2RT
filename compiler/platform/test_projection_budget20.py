# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace
from unittest import TestCase

from compiler.v04.commands import Kernel, Launch, Signature, Wait

from .projection20 import resident_census
from .projection_budget20 import Candidate, select


def candidate(mode, resident, savings):
    providers = {"auto": ("m28", "m1"), "m28": ("m28",), "m1": ("m1",), "control": ()}[mode]
    plan = SimpleNamespace(graph20={"providers": providers}, digest="typed-" + mode)
    return Candidate(mode, SimpleNamespace(plan=plan), resident, savings)


class ProjectionBudget20Test(TestCase):
    def test_replan_prefers_calibration_only_among_full_census_fits(self):
        rows = {item.mode: item for item in (candidate("auto", (100, 90), (300, 260)),
                                            candidate("m28", (95, 80), (200, 140)),
                                            candidate("m1", (90, 85), (100, 120)),
                                            candidate("control", (80, 75), (0, 0)))}
        result = select(rows.__getitem__, (95, 85))
        self.assertEqual(result.candidate.mode, "m28")
        self.assertEqual(result.argv(), ("--graph20-mode", "m28", "--graph20-budget", "95", "85"))
        self.assertEqual([row["fits"] for row in result.record()["candidates"]], [False, True, True, True])
        self.assertEqual(select(rows.__getitem__, (90, 85)).candidate.mode, "m1")
        self.assertEqual(select(rows.__getitem__, (90, 78)).candidate.mode, "control")
        self.assertEqual(select({"auto": rows["auto"]}.__getitem__, (100, 90)).candidate.mode, "auto")
        with self.assertRaisesRegex(ValueError, "no W20 graph fits"):
            select(rows.__getitem__, (78, 90))

    def test_counts_each_padded_image_once_per_domain_and_all_guards(self):
        kernel = Kernel(Signature("fixture", (), ()), "fixture", (), 4, 16, frozenset(), lambda _: ())
        step = SimpleNamespace(commands=(Launch(0, kernel, ()), Launch(0, kernel, ()), Wait(0),
                                         Launch(1, kernel, ()), Wait(1)))
        graph = SimpleNamespace(plan=SimpleNamespace(capacities={(0, 0): 4096, (0, 3): 64, (1, 1): 128},
                                                      steps=(step, step)))
        payload = b"x" * 65
        spec = dict(sha256=sha256(payload).hexdigest(), payload_bytes=len(payload))
        self.assertEqual(resident_census(graph, {"fixture": (spec, payload)}, (64, 0)), (4480, 320))
        with self.assertRaisesRegex(ValueError, "unverified resident image"):
            resident_census(graph, {"fixture": (spec, b"y" * 65)})

    def test_budget_compares_fast_variants_of_the_projection_ablations(self):
        rows = {item.mode: item for item in (candidate("auto", (100, 90), (300, 260)),
                                            candidate("m28", (95, 80), (200, 140)),
                                            candidate("m1", (90, 85), (100, 120)),
                                            candidate("control", (80, 75), (0, 0)))}

        def fast(legacy):
            return replace(legacy, fast_pack=True, pack_savings_ns=(90, 85),
                           resident_bytes=(legacy.resident_bytes[0]+1, legacy.resident_bytes[1]+1))

        result = select(rows.__getitem__, (95, 86), build_fast=fast)
        self.assertEqual(result.candidate.mode, "m1")
        self.assertTrue(result.candidate.fast_pack)
        self.assertEqual(len(result.candidates), 8)
        self.assertIn("--graph20-fast-pack", result.argv())
        result = select(rows.__getitem__, (100, 90), build_fast=fast)
        self.assertEqual(result.candidate.mode, "auto")
        self.assertFalse(result.candidate.fast_pack)
