# SPDX-License-Identifier: Apache-2.0
import unittest
from pathlib import Path

from compiler.v04.policy20 import Policy, load_prices
from tools.hpc.prices20 import export


class Pricing(unittest.TestCase):
    def test_ledger(self):
        rows = export(Path(__file__).resolve().parents[2] / "docs/research")["regions"]
        self.assertEqual(rows, list(load_prices().values()))
        for mode in ("control", "m1", "m28", "both", "auto"):
            policy = Policy(mode, (1 << 30, 1 << 30))
            for p in rows:
                a, n, k = p["pd"], p["n"], p["k"]
                if p["rows"] == 28:
                    self.assertEqual(policy.choose_m28(a, 28, n, k, n), mode in ("m28", "both", "auto"))
                else:
                    self.assertEqual(policy.choose_m1(a, n, k, output_head=p["head"]), mode in ("m1", "both", "auto"))
            self.assertEqual(len(policy.report()["regions"]), 18)

    def test_budget(self):
        policy = Policy("auto", (5 << 20, 1 << 30))
        self.assertFalse(policy.choose_m28(0, 28, 2048, 2048, 2048))
        self.assertTrue(policy.choose_m28(1, 28, 2048, 2048, 2048))
        with self.assertRaises(ValueError):
            policy.fit([6 << 20, 0])
        policy.fit([4 << 20, 6 << 20])
        self.assertEqual(policy.report()["allocated"], (4 << 20, 6 << 20))

    def test_never_promote_unmeasured_layout_or_head(self):
        policy = Policy("auto", (1 << 30, 1 << 30))
        for shape in ((0, 26, 512, 2048, 512), (0, 28, 512, 2048, 576),
                      (0, 28, 512, 2049, 512), (1, 28, 4096, 2048, 4096)):
            self.assertFalse(policy.choose_m28(*shape))
        self.assertFalse(policy.choose_m1(0, 65280, 2048))
        self.assertFalse(policy.choose_m1(0, 2048, 2048, output_head=True))
        with self.assertRaises(ValueError):
            policy.choose_m1(True, 512, 2048)
