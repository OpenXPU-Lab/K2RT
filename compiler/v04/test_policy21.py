# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from statistics import median_high
from unittest import TestCase
from unittest.mock import patch

from . import policy21 as w21


BUDGET = (w21.CAPACITY,) * 2


class Policy21Test(TestCase):
    def test_auto_uses_two_same_contract_registry_comparisons(self):
        policy = w21.Policy21("auto", BUDGET)
        for pd in (0, 1):
            self.assertTrue(policy.choose_compact(pd, 6144, 2048, 6144))
            self.assertTrue(policy.choose_split(pd, 2048, 6144))
        prices = policy.calibration["regions"]
        for chosen in policy.report()["regions"]:
            family, pd, shape = (chosen[k] for k in ("family", "pd", "shape"))
            price, = (row for row in prices if (row["family"], row["pd"], row["shape"]) == (family, pd, shape))
            sample_ns = [t for r in price["evidence"] for t in r["samples_ns"][1]]
            self.assertEqual(chosen["recipe"], w21.ARMS[family][1])
            self.assertEqual(chosen["score_ns"], median_high(sample_ns))
            self.assertEqual(chosen["contract"], w21.CONTRACTS[family])
            self.assertEqual(len(sample_ns), 48 if family == "compact" else 24)

    def test_forced_modes_and_unmeasured_shapes(self):
        for mode in ("compact", "split", "both"):
            policy = w21.Policy21(mode, BUDGET)
            self.assertEqual(policy.choose_compact(0, 512, 2048, 512), mode != "split")
            self.assertEqual(policy.choose_split(1, 2048, 2048), mode != "compact")
        policy = w21.Policy21("auto", BUDGET)
        self.assertFalse(policy.choose_compact(0, 2048, 6144, 2176))
        self.assertFalse(policy.choose_compact(0, 128, 2048, 256))
        self.assertFalse(policy.choose_split(0, 2048, 4096))
        self.assertFalse(policy.choose_split(0, 2048, 6143))
        self.assertTrue(policy.choose_split(0, 65280, 2048, output_head=True))
        self.assertEqual(policy.report()["regions"][0]["shape"], [1, 64])

    def test_budget_gates_incremental_scratch_and_complete_arenas(self):
        policy = w21.Policy21("auto", BUDGET)
        exact, split = w21.extents("split", (1, 192))
        self.assertEqual(split - exact, 3072)
        self.assertFalse(policy.choose_split(0, 2048, 6144, available_bytes=exact))
        self.assertTrue(policy.choose_split(0, 2048, 6144, available_bytes=split))
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            w21.Policy21("split", BUDGET).choose_split(0, 2048, 6144, available_bytes=exact)
        original, compact = w21.extents("compact", (28, 2048, 64, 2048))
        self.assertLess(compact, original)
        self.assertTrue(policy.choose_compact(0, 2048, 2048, 2048, available_bytes=compact))
        self.assertTrue(policy.fit((BUDGET[0], 0)))
        with self.assertRaisesRegex(ValueError, "whole graph"):
            policy.fit((BUDGET[0] + 1, 0))

    def test_hardware_capability_and_price_identity_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "unmeasured W21 hardware"):
            w21.Policy21("auto", BUDGET, hardware="other")
        with self.assertRaisesRegex(ValueError, "W21 physical domain"):
            w21.Policy21("auto", BUDGET).choose_split(True, 2048, 2048)
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            w21.Policy21("auto", BUDGET, capabilities=w21.CAPABILITIES["split"]).choose_compact(0, 512, 2048, 512)
        with patch.object(Path, "read_bytes", return_value=b"{}"), self.assertRaisesRegex(ValueError, "changed W21"):
            w21.Policy21("auto", BUDGET)

    def test_check_target_requires_distinct_grants_and_exact_native(self):
        grant = {"pd": 0, "ordinal": 0, "pci": 256, "model": 0}
        with self.assertRaisesRegex(ValueError, "physical domain grants"):
            w21.check_target([grant, grant], w21.GRAPH_NATIVE, Path("unused"))
        with self.assertRaisesRegex(ValueError, "unmeasured projection library"):
            w21.check_target([grant], "other", Path("unused"))
