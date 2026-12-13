# SPDX-License-Identifier: Apache-2.0
"""Offline request-selection tests against the published measured windows."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from compiler.portfolio import digest
from examples.kl1_v04 import portfolio_compare as comparison


WIDE = (5_200_000_000, 3_000_000_000)
NARROW = (3_600_000_000, 1_600_000_000)


class ResidentRequestPortfolioTest(unittest.TestCase):
    def test_shared_registry_selects_with_roomy_and_narrow_limits(self):
        roomy = comparison.choose(WIDE, comparison.ARITHMETIC)
        narrow = comparison.choose(NARROW, comparison.ARITHMETIC)
        self.assertEqual((roomy["recipe"], narrow["recipe"]), ("head6-dual-siblings", "compact-reuse"))
        self.assertEqual((roomy["score_ns"], narrow["score_ns"]), (599_618_935, 4_094_720_761))
        for decision in (roomy, narrow):
            self.assertEqual((decision["measured_windows"], decision["candidate_recipes"]), (8, 6))
            self.assertEqual(decision["decision_sha256"], digest({k: v for k, v in decision.items()
                                                                if k != "decision_sha256"}))
            self.assertTrue(all(peak <= limit for peak, limit in zip(decision["selection"]["calibrated_capacity"],
                                                                     decision["capacity_budget"], strict=True)))

    def test_exact_contract_and_arithmetic_permission_are_required(self):
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            comparison.choose(WIDE, {comparison.EXACT})
        with self.assertRaisesRegex(ValueError, "explicit arithmetic contract"):
            comparison.choose(WIDE, set())
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            comparison.choose(NARROW, {"folded-head6"})
        self.assertEqual(comparison.choose(WIDE, {"folded-nine"})["recipe"], "fold9")

    def test_missing_capability_and_physical_budget(self):
        decision = comparison.choose(WIDE, comparison.ARITHMETIC, capabilities={"cl", "sdnn"})
        self.assertEqual(decision["recipe"], "compact-reuse")
        pd0, pd1 = decision["selection"]["calibrated_capacity"]
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            comparison.choose((pd0 - 1, pd1), {"compact-paired"})

    def test_real_runner_arguments_and_native_identity(self):
        args = SimpleNamespace(**{key: Path(key) for key in ("bundle", "weights", "native", "grant", "out")})
        for arithmetic, flags in (({"compact-paired"}, ("--paired-all", "--stream16", "--stream16-reuse")),
                                  ({"folded-head6"}, ("--fast16-rect-mac", "--schedule", "siblings"))):
            decision = comparison.choose(WIDE, arithmetic)
            argv = comparison.arguments(args, decision)
            self.assertTrue(all(flag in argv for flag in flags))
            self.assertEqual(argv[argv.index("--native-sha256") + 1],
                             decision["selection"]["binding"]["provider_sha256"])

    def test_modified_compact_calibration_is_rejected(self):
        raw = comparison.COMPACT.read_bytes()
        with TemporaryDirectory() as folder:
            changed = Path(folder) / "modified.json"
            changed.write_bytes(raw + b" ")
            with self.assertRaisesRegex(ValueError, "published SHA-256"):
                comparison.choose(WIDE, comparison.ARITHMETIC, compact_path=changed)


if __name__ == "__main__":
    unittest.main()
