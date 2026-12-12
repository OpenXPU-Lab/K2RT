"""Host regressions for logical-card placement and its preflight entry."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
import os
import sys
import unittest
from unittest.mock import patch

from examples.kl1_v04.archives import Step, Weight

from . import auto_card, matrix, q8_lanes, split, stacked, wide
from .commands import Copy, Launch, Operation, View, Wait
from .q8_panel import Packing, PanelShape


PROJECTION = q8_lanes.Projection("interleave")
WORK_LIMIT = 1 << 28
FAST = auto_card.Card(weight_bytes_per_ns=10, staged_bytes_per_us=1_000_000, copy_setup_ns=10)
SLOW = replace(FAST, staged_bytes_per_us=40, copy_setup_ns=1_000_000)


def graph(rows=(28, 1), width=1024, k=2048):
    shape = PanelShape(width, k)
    weights = tuple(Weight(128 + i * shape.bytes, View(0, 0, i * shape.bytes, shape.bytes)) for i in range(2))
    packing = tuple(Packing(w.view, w.view, shape) for w in weights)
    caps = {(0, 0): 2 * shape.bytes, (0, 1): max(rows) * k * 4, (0, 2): 2 * max(rows) * width * 4}
    steps = []
    for m in rows:
        x = View(0, 1, 0, m * k * 4)
        output = tuple(View(0, 2, i * m * width * 4, m * width * 4) for i in range(2))
        operands = tuple((w.view, x, y, width, k, m) for w, y in zip(weights, output, strict=True))
        operations = tuple(Operation(0, PROJECTION.RAW, args) for args in operands)
        launches = tuple(Launch(0, PROJECTION.KERNELS[m != 1], (*args, width)) for args in operands)
        steps.append(Step(operations, (*launches, Wait(0)), m, 0,
                          {(0, f"output-{i}"): y for i, y in enumerate(output)}, {}, f"fixture-{m}"))
    return tuple(steps), caps, weights, packing


def compile_card(program, card):
    return auto_card.plan(*program, PROJECTION.KERNELS, WORK_LIMIT, 9, 6, card=card)


def alternatives(decision):
    return {row["name"]: row for row in decision["alternatives"]}


class CardSelection(unittest.TestCase):
    def test_join_scores_physical_calls_and_padding(self):
        from .matrix_usage import inventory
        for shape in ((28, 1), (4, 1)):
            program = graph(rows=shape)
            output = auto_card.plan(*program, PROJECTION.KERNELS, WORK_LIMIT, 9, 9,
                                    card=FAST, join_rows=True)
            stats = alternatives(output[-1])[output[-1]["selected"]]
            count = 0
            for step in output[0]:
                for op in step.commands:
                    if isinstance(op, Launch):
                        count += op.arguments[-1] if op.kernel.symbol == "xdnn_i8_products" else 1
                groups = inventory(step.commands)
                self.assertEqual(sum(row["count"] for row in groups), 2)
                for row in groups:
                    self.assertEqual(row["calls"], 1)
                    self.assertEqual(row["m"], 96 if step.tokens > 1 else 32)
                    self.assertEqual(row["useful_int8_macs"]*32,
                                     row["submitted_int8_macs"]*(step.tokens if step.tokens > 1 else 3))
            self.assertEqual(stats["submissions"], count)

    def test_bridge_cost_changes_single_and_dual_selection_without_changing_terms(self):
        program = graph()
        single = compile_card(program, SLOW)
        dual = compile_card(program, FAST)
        self.assertEqual(single[-1]["selected"], "one")
        self.assertEqual(dual[-1]["selected"], "parallel")
        self.assertEqual({owner for owner, _ in single[1]}, {0})
        self.assertEqual({owner for owner, _ in dual[1]}, {0, 1})

        single_stats, dual_stats = (alternatives(result[-1]) for result in (single, dual))
        self.assertEqual(single_stats["one"]["bridge_bytes"], 0)
        self.assertEqual(single_stats["parallel"]["bridge_bytes"], dual_stats["parallel"]["bridge_bytes"])
        self.assertEqual(dual_stats["parallel"]["copies"], 2 * len(program[0]))
        self.assertGreater(single_stats["parallel"]["rank_cost"], single_stats["one"]["rank_cost"])
        self.assertLess(dual_stats["parallel"]["rank_cost"], dual_stats["one"]["rank_cost"])
        expected_bytes = 0
        for source, lowered in zip(program[0], dual[0], strict=True):
            outbound, inbound = [op for op in lowered.commands if isinstance(op, Copy)]
            self.assertEqual(outbound.source, source.commands[0].arguments[1])
            self.assertEqual(inbound.destination, source.io[0, "output-1"])
            expected_bytes += outbound.source.size + inbound.source.size
        self.assertEqual(dual_stats["parallel"]["bridge_bytes"], expected_bytes)

        for result in (single, dual):
            steps, caps = result[:2]
            split.validate_program(steps, caps)
            for old, compiled in zip(program[0], steps, strict=True):
                self.assertEqual(compiled.io, old.io)
                kernels = [op.kernel for op in compiled.commands if isinstance(op, Launch)]
                self.assertNotIn(matrix.FC, kernels)
                reducer, terms = (stacked.REDUCE, 9) if old.tokens == 1 else (wide.REDUCE, 6)
                sums = [op for op in compiled.commands if isinstance(op, Launch) and op.kernel == reducer]
                self.assertEqual([op.arguments[-1] for op in sums], [terms, terms])

    def test_hbm_budget_filters_candidates_before_speed_ranking(self):
        program = graph()
        unrestricted = alternatives(compile_card(program, FAST)[-1])
        one_budget = tuple(unrestricted["one"]["page_rounded_buffers"])
        dual_budget = tuple(unrestricted["parallel"]["page_rounded_buffers"])
        self.assertLess(dual_budget[0], one_budget[0])

        one = compile_card(program, replace(FAST, budgets=one_budget))[-1]
        self.assertEqual(one["selected"], "one")
        self.assertEqual(alternatives(one)["parallel"]["rejected"], "HBM budget")
        dual = compile_card(program, replace(SLOW, budgets=dual_budget))[-1]
        self.assertNotEqual(dual["selected"], "one")
        self.assertEqual(alternatives(dual)["one"]["rejected"], "HBM budget")
        with self.assertRaisesRegex(ValueError, "no eligible card schedule.*HBM budget"):
            compile_card(program, replace(FAST, budgets=(0, 0)))

    def test_single_phase_graphs_do_not_require_both_projection_rewrites(self):
        for rows, reduction, terms in ((1, stacked.REDUCE, 9), (28, wide.REDUCE, 6)):
            with self.subTest(rows=rows):
                steps, caps, _, _, _, decision = compile_card(graph((rows,)), FAST)
                split.validate_program(steps, caps)
                self.assertIn(decision["selected"], alternatives(decision))
                launches = [op for op in steps[0].commands if isinstance(op, Launch)]
                self.assertNotIn(matrix.FC, [op.kernel for op in launches])
                self.assertEqual([op.arguments[-1] for op in launches if op.kernel == reduction],
                                 [terms, terms])

    def test_single_phase_still_rejects_an_unconverted_fc(self):
        with self.assertRaisesRegex(ValueError, "no eligible card schedule.*unstacked projection would change precision"):
            compile_card(graph((1,), k=128), FAST)


class CardCommandBoundaries(unittest.TestCase):
    def setUp(self):
        self.card = replace(FAST, page_bytes=128, budgets=(256, 128))
        self.caps = {(0, 3): 65, (1, 3): 64}
        a, b = View(0, 3, 0, 64), View(1, 3, 0, 64)
        kernel = matrix.kernel("host_boundary", 0, 0, lambda _: ())
        self.local, self.peer = Launch(0, kernel, ()), Launch(1, kernel, ())
        self.copy = Copy(a, b)
        self.step = replace(graph()[0][0], commands=())

    def estimate(self, commands):
        return auto_card.estimate((replace(self.step, commands=commands),), self.caps, self.card)

    def test_page_guards_and_bridge_wave_costs(self):
        ops = (self.local, self.peer, Wait(0), Wait(1), self.copy, self.peer, Wait(1))
        self.assertEqual(self.estimate(ops), dict(rank_cost=2 * self.card.submit_ns + self.card.copy_setup_ns
                                                  + 64 * 1000 // self.card.staged_bytes_per_us,
                                                page_rounded_buffers=[256, 128], bridge_bytes=64,
                                                copies=1, submissions=3))
        for budgets in ((255, 128), (256, 127)):
            with self.subTest(budgets=budgets), self.assertRaisesRegex(ValueError, "HBM budget"):
                auto_card.estimate((replace(self.step, commands=ops),), self.caps, replace(self.card, budgets=budgets))
        for caps in ({(2, 3): 64}, {(0, 3): 0}, {(0, 3): (1 << 32) - 63}):
            with self.subTest(caps=caps), self.assertRaisesRegex(ValueError, "invalid physical extent"):
                auto_card.estimate((self.step,), caps, self.card)

    def test_missing_extra_and_unsafe_cross_stream_boundaries_are_rejected(self):
        same_owner = replace(self.copy, destination=View(0, 4, 0, 64))
        unequal = replace(self.copy, destination=replace(self.copy.destination, size=32))
        cases = (((self.local, self.copy, Wait(0)), "unsafe bridge"),
                 ((self.local, self.peer, Wait(0), self.copy, Wait(1)), "unsafe bridge"),
                 ((same_owner,), "unsafe bridge"), ((unequal,), "unsafe bridge"),
                 ((self.local, Wait(1)), "invalid fence"),
                 ((self.local, Wait(0), Wait(0)), "invalid fence"),
                 ((self.local, self.peer, Wait(0)), "missing final fence"))
        for sequence, message in cases:
            with self.subTest(sequence=sequence), self.assertRaisesRegex(ValueError, message):
                self.estimate(sequence)

    def test_wait_blocks_later_submissions_without_discarding_actual_overlap(self):
        overlap = (self.local, self.peer, Wait(0), Wait(1))
        ordered = (self.local, Wait(0), self.peer, Wait(1))
        peer_stays_pending = (self.local, self.local, self.peer, Wait(0), self.peer, Wait(1))
        for sequence, submit_intervals in ((overlap, 1), (ordered, 2), (peer_stays_pending, 3)):
            with self.subTest(sequence=sequence):
                estimate = self.estimate(sequence)
                self.assertEqual(estimate["rank_cost"], self.card.submit_ns * submit_intervals)
                self.assertEqual((estimate["bridge_bytes"], estimate["copies"]), (0, 0))


class CardEntrypoint(unittest.TestCase):
    def setUp(self):
        self.argv = ["run", "--assets", "offline", "--stage", "model", "--profile", "single-last",
                     "--reference", "offline", "--weights", "offline", "--preflight", "--steps", "2",
                     "--simd-v2", "offline", "--simd-v2-review-sha", "0" * 64, "--simd-max-terms", str(WORK_LIMIT),
                     "--lane-weights", "interleave", "--resident"]

    def preflight(self, flags):
        from examples.kl1_v04 import run

        def catalog(*kernels):
            return {kernel.symbol: (dict(sha256="0" * 64, pc=0, payload_bytes=4), b"host") for kernel in kernels}

        steps, caps, weights, _ = graph()
        argv = [*self.argv, *flags]
        if "--matrix-terms" in flags:
            argv.extend(("--matrix-images", "offline"))
        with ExitStack() as context:
            context.enter_context(patch.object(sys, "argv", argv))
            context.enter_context(patch.dict(os.environ))
            context.enter_context(patch.object(run.a, "load_images", return_value={}))
            context.enter_context(patch.object(run.a, "load_reference", return_value={"fixture": True}))
            context.enter_context(patch.object(run.profiles, "single_last", return_value=(caps, steps, weights)))
            context.enter_context(patch.object(run.simd_plan, "load_images", return_value=catalog(*PROJECTION.KERNELS)))
            context.enter_context(patch.object(matrix, "catalog", return_value=catalog(
                matrix.SCAN, matrix.TRIPLE, matrix.SIX, matrix.SUM, matrix.ENCODE, matrix.SHORT)))
            context.enter_context(patch.object(stacked, "image", return_value=catalog(stacked.REDUCE)))
            context.enter_context(patch.object(wide, "image", return_value=catalog(wide.REDUCE)))
            native = context.enter_context(patch.object(run, "Native"))
            output = context.enter_context(redirect_stdout(StringIO()))
            run.main()
            native.assert_not_called()
        return json.loads(output.getvalue())

    def test_default_entry_plans_card_but_force_single_preserves_control(self):
        flags = ("--matrix-terms", "6", "--stacked-terms", "9", "--wide-terms", "6")
        planned = self.preflight(flags)
        self.assertIn(planned["card_decision"]["selected"], alternatives(planned["card_decision"]))
        self.assertTrue(planned["effective_shared_scales"])
        self.assertEqual([planned[key] for key in ("matrix_terms", "stacked_terms", "wide_terms")], [6, 9, 6])
        force = self.preflight((*flags, "--force-single"))
        self.assertIsNone(force["card_decision"])
        self.assertFalse(force["effective_shared_scales"])
        self.assertEqual({item["owner"] for item in force["allocations"]}, {0})
        self.assertEqual([call["copy_bytes"] for call in force["calls"]], [0, 0])

    def test_one_step_preflight_uses_auto_for_prefill_only(self):
        planned = self.preflight(("--matrix-terms", "6", "--stacked-terms", "9", "--wide-terms", "6",
                                  "--steps", "1"))
        self.assertIsNotNone(planned["card_decision"])
        self.assertEqual(len(planned["calls"]), 1)
        launches = planned["calls"][0]["launches"]
        self.assertEqual(sum(count for key, count in launches.items() if key.endswith(wide.REDUCE.symbol)), 2)
        self.assertFalse(any(key.endswith(stacked.REDUCE.symbol) for key in launches))

    def test_cli_pins_schedule_with_replay_and_overlap(self):
        planned = self.preflight(("--matrix-terms", "6", "--stacked-terms", "9", "--wide-terms", "6",
                                  "--schedule", "one", "--replay", "--overlap"))
        self.assertEqual(planned["card_decision"]["requested"], "one")
        self.assertEqual(planned["card_decision"]["selected"], "one")
        self.assertEqual({item["owner"] for item in planned["allocations"]}, {0})
        self.assertEqual(sum(call["copy_bytes"] for call in planned["calls"]), 0)

    def test_legacy_precision_and_explicit_placement_still_bypass_auto(self):
        with patch.object(auto_card, "plan", side_effect=AssertionError("original route selected auto")):
            original = self.preflight(())
        self.assertEqual(original["numerical_contract"], "original")
        self.assertIsNone(original["matrix_terms"])
        self.assertIsNone(original["card_decision"])
        for flags, terms in ((("--matrix-terms", "1"), 1), (("--matrix-terms", "4"), 4),
                             (("--matrix-terms", "6", "--stacked-terms", "6"), 6),
                             (("--matrix-terms", "6", "--stacked-terms", "9", "--wide-terms", "6",
                               "--fanout", "parallel"), 6)):
            with self.subTest(flags=flags):
                with patch.object(auto_card, "plan", side_effect=AssertionError("legacy route selected auto")):
                    planned = self.preflight(flags)
                self.assertEqual(planned["matrix_terms"], terms)
                self.assertIsNone(planned["card_decision"])
                self.assertFalse(planned["effective_shared_scales"])
        explicit = self.preflight(("--matrix-terms", "4", "--fanout", "parallel"))
        self.assertEqual({item["owner"] for item in explicit["allocations"]}, {0, 1})
        self.assertTrue(all(call["copy_bytes"] > 0 for call in explicit["calls"]))

    def test_force_single_rejects_conflicting_cli_placement(self):
        from examples.kl1_v04 import run

        flags = ["--matrix-terms", "6", "--stacked-terms", "9", "--wide-terms", "6",
                 "--force-single", "--fanout", "parallel"]
        with patch.object(sys, "argv", self.argv + flags), patch.object(run, "operate") as operate:
            with redirect_stderr(StringIO()) as output, self.assertRaises(SystemExit) as raised:
                run.main()
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("force-single requires an unpartitioned matrix graph", output.getvalue())
            operate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
