# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
from hashlib import sha256
from struct import pack
from unittest import TestCase

from compiler.lowbit.acceptance import (Arithmetic, Case, Device, DeviceReadback, GraphPlan, GraphReadback,
                                         NumericOutput, OutputRange, Rule, compare, compare_graph)
from compiler.lowbit.provider import Precision


F32 = Precision("f32", "raw-f32", "f32", "f32", "f32", "f16-scale", "rne", scale_subnormals="preserve")
CANDIDATE = Arithmetic(F32, "1" * 64)
ALTERNATE = Arithmetic(replace(F32, activation="q8_K"), "2" * 64)
DEVICE = Device("kl1", "3" * 64, "4" * 64, "5" * 64)
RECEIPT = "6" * 64
GRAPH = "7" * 64
LAYER = Case("8" * 64, "9" * 64, (12, 7, 5), OutputRange("layer-0", 0, 3, 3))


def trial(case=LAYER, *, words=pack("<3f", 1, 2, 3), arithmetic=CANDIDATE, dtype="f32", limit=None):
    ref = NumericOutput(case, arithmetic, dtype, words)
    rule = Rule(case, CANDIDATE, arithmetic, DEVICE, dtype, sha256(words).hexdigest(), limit)
    return rule, ref


def capture(case=LAYER, *, words=pack("<3f", 1, 2, 3), arithmetic=CANDIDATE, device=DEVICE, receipt=RECEIPT, complete=True):
    output = NumericOutput(case, arithmetic, arithmetic.precision.output, words)
    return DeviceReadback(output, device, receipt, sha256(words).hexdigest(), complete)


class AcceptanceTest(TestCase):
    def test_standalone_raw_is_not_a_model(self):
        blocks = replace(LAYER, gguf_sha256=None, raw_blocks_sha256="8" * 64)
        rule, ref = trial(blocks)
        self.assertTrue(compare(rule, ref, capture(blocks), receipt_sha256=RECEIPT).accepted)
        for other in (LAYER, replace(blocks, raw_blocks_sha256="b" * 64)):
            self.assertEqual(compare(rule, ref, capture(other), receipt_sha256=RECEIPT).status, "case-mismatch")
        with self.assertRaises(ValueError):
            replace(blocks, graph_sha256=GRAPH)
        with self.assertRaises(ValueError):
            replace(blocks, gguf_sha256=LAYER.gguf_sha256)

    def test_exact_checks_all_raw_words_even_at_equal_top1(self):
        rule, ref = trial(words=pack("<3f", 0, 2, 3))
        same = compare(rule, ref, capture(words=ref.words), receipt_sha256=RECEIPT)
        self.assertTrue(same.accepted)
        self.assertEqual(same.different_words, 0)
        changed = compare(rule, ref, capture(words=pack("<3f", -0.0, 2, 3)), receipt_sha256=RECEIPT)
        self.assertFalse(changed.accepted)
        self.assertEqual((changed.different_words, changed.max_abs_error), (1, 0))

    def test_explicit_bound_can_use_mathematical_f64_reference(self):
        rule, ref = trial(words=pack("<3d", 1, 2.125, 3), arithmetic=ALTERNATE, dtype="f64", limit=0.125)
        passed = compare(rule, ref, capture(), receipt_sha256=RECEIPT)
        self.assertEqual((passed.max_abs_error, passed.different_words), (0.125, None))
        self.assertTrue(passed.accepted)
        self.assertFalse(compare(replace(rule, max_abs_error=0.124), ref, capture(), receipt_sha256=RECEIPT).accepted)
        with self.assertRaisesRegex(ValueError, "same arithmetic"):
            replace(rule, max_abs_error=None)
        for limit in (True, -1, float("inf"), float("nan"), 1 << 5000):
            with self.subTest(limit=str(limit)[:20]), self.assertRaises(ValueError):
                replace(rule, max_abs_error=limit)

    def test_bfloat16_and_binary16_are_compared_in_their_own_representation(self):
        for dtype, words, altered in (("bf16", pack("<3H", 0x3F80, 0x4000, 0x4040), pack("<3H", 0x3F80, 0x4001, 0x4040)),
                                      ("f16", pack("<3e", 1, 2, 3), pack("<3e", 1, 2.015625, 3))):
            with self.subTest(dtype=dtype):
                arithmetic = replace(CANDIDATE, precision=replace(F32, output=dtype))
                ref = NumericOutput(LAYER, arithmetic, dtype, words)
                rule = Rule(LAYER, arithmetic, arithmetic, DEVICE, dtype, sha256(words).hexdigest(), 0.015625)
                observed = capture(words=altered, arithmetic=arithmetic)
                result = compare(rule, ref, observed, receipt_sha256=RECEIPT)
                self.assertTrue(result.accepted)
                self.assertEqual((result.different_words, result.max_abs_error), (1, 0.015625))

    def test_refuses_weight_input_range_or_arithmetic_changes(self):
        rule, ref = trial()
        for case in (replace(LAYER, gguf_sha256="a" * 64), replace(LAYER, input_sha256="b" * 64),
                     replace(LAYER, output=replace(LAYER.output, name="other"))):
            with self.subTest(case=case):
                result = compare(rule, ref, capture(case), receipt_sha256=RECEIPT)
                self.assertEqual(result.status, "case-mismatch")
        for arithmetic in (ALTERNATE, replace(CANDIDATE, order_sha256="a" * 64)):
            with self.subTest(arithmetic=arithmetic):
                result = compare(rule, ref, capture(arithmetic=arithmetic), receipt_sha256=RECEIPT)
                self.assertEqual(result.status, "device-or-contract-mismatch")
        bad_ref = replace(ref, words=pack("<3f", 0, 2, 3))
        self.assertEqual(compare(rule, bad_ref, capture(), receipt_sha256=RECEIPT).status, "reference-mismatch")

    def test_prefix_fork_is_reported_without_comparing_logits(self):
        rule, ref = trial()
        cases = (((12, 3, 5), (1, 7, 3)), ((12, 7), (2, 5, None)), ((12, 7, 5, 8), (3, None, 8)))
        for prefix, fork in cases:
            with self.subTest(prefix=prefix):
                other = replace(LAYER, prefix=prefix, input_sha256="a" * 64)
                result = compare(rule, ref, capture(other), receipt_sha256=RECEIPT)
                self.assertEqual((result.status, result.fork), ("different-prefix", fork))
                self.assertIsNone(result.different_words)
                self.assertFalse(result.accepted)

    def test_requires_device_binding_full_readback_and_finite_values(self):
        rule, ref = trial()
        wrong_device = replace(DEVICE, physical_sha256="b" * 64)
        self.assertEqual(compare(rule, ref, capture(device=wrong_device), receipt_sha256=RECEIPT).status,
                         "device-or-contract-mismatch")
        self.assertEqual(compare(rule, ref, capture(), receipt_sha256="a" * 64).status, "device-or-contract-mismatch")
        self.assertEqual(compare(rule, ref, capture(complete=False), receipt_sha256=RECEIPT).status, "incomplete")
        with self.assertRaisesRegex(ValueError, "SHA mismatch"):
            replace(capture(), readback_sha256="a" * 64)
        with self.assertRaisesRegex(ValueError, "readback"):
            capture(words=pack("<2f", 1, 2))
        bad_words = pack("<3f", 1, float("nan"), 3)
        strict, gold = trial(words=bad_words)
        self.assertEqual(compare(strict, gold, capture(words=bad_words), receipt_sha256=RECEIPT).status, "nonfinite-output")

    def test_graph_acceptance_requires_fully_covered_pinned_graph_readback(self):
        left = replace(LAYER, graph_sha256=GRAPH, output=OutputRange("logits", 0, 2, 4))
        right = replace(left, output=OutputRange("logits", 2, 4, 4))
        words = pack("<2f", 1, 2)
        cases = (trial(left, words=words), trial(right, words=words))
        rules, refs = zip(*cases, strict=True)
        plan = GraphPlan(GRAPH, rules)
        both = (capture(left, words=words), capture(right, words=words))
        observed = GraphReadback(GRAPH, RECEIPT, True, both)
        self.assertTrue(compare_graph(plan, refs, observed, receipt_sha256=RECEIPT).accepted)
        self.assertEqual(compare_graph(plan, refs, replace(observed, outputs=both[:1]), receipt_sha256=RECEIPT).status,
                         "incomplete-graph")
        self.assertFalse(compare_graph(plan, refs, replace(observed, complete=False), receipt_sha256=RECEIPT).accepted)
        self.assertFalse(compare_graph(plan, refs, observed, receipt_sha256="a" * 64).accepted)
        self.assertFalse(compare_graph(plan, refs, replace(observed, outputs=both[::-1]), receipt_sha256=RECEIPT).accepted)
        fork = replace(right, prefix=(12, 7, 6))
        forked = replace(observed, outputs=(both[0], capture(fork, words=words)))
        result = compare_graph(plan, refs, forked, receipt_sha256=RECEIPT)
        self.assertFalse(result.accepted)
        self.assertEqual(result.outputs[1].fork, (2, 5, 6))
        for invalid in ((trial()[0],), rules[:1], (rules[0], rules[0]),
                        (rules[0], replace(rules[1], case=replace(right, input_sha256="a" * 64)))):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                GraphPlan(GRAPH, invalid)
