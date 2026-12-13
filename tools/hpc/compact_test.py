# SPDX-License-Identifier: Apache-2.0
"""Check complete replay and reject damaged compact-slice records."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from .compact import replay


class CompactLedger(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        cls.ledger = json.loads((root / "docs/research/hpc-compact-ledger.json").read_bytes())

    def test_complete_study(self):
        results = replay(self.ledger)
        confirms = [row for row in results if row["stage"] == "confirm"]
        self.assertEqual(len(results), 15)
        self.assertEqual(len(confirms), 10)
        self.assertTrue(all(row["count"] == 24 and row["confirmed"] for row in confirms))

    def test_reject_missing_study_records(self):
        damaged = deepcopy(self.ledger)
        damaged["cases"].pop()
        with self.assertRaises(ValueError):
            replay(damaged)
        damaged = deepcopy(self.ledger)
        damaged["windows"].pop("ccdiagzero01")
        with self.assertRaises(ValueError):
            replay(damaged)

    def test_reject_missing_geometry_identity_or_reference(self):
        for field in ("shape", "tensors", "images", "outputs", "accuracy", "sampled_hbm_bytes", "verification"):
            with self.subTest(field=field):
                damaged = deepcopy(self.ledger)
                del damaged["cases"][-1][field]
                with self.assertRaises(ValueError):
                    replay(damaged)

    def test_reject_wrong_retirement_or_pair_order(self):
        for field in ("transfer_bytes_in_trials", "waits", "readbacks"):
            with self.subTest(field=field):
                damaged = deepcopy(self.ledger)
                damaged["cases"][-1][field] += 1
                with self.assertRaises(ValueError):
                    replay(damaged)
        damaged = deepcopy(self.ledger)
        damaged["cases"][-1]["trials"][4][1] = "A"
        with self.assertRaises(ValueError):
            replay(damaged)

    def test_reject_zero_sign_or_poison_contract_drift(self):
        damaged = deepcopy(self.ledger)
        zero = next(case for case in damaged["cases"] if case["sample"] == "zero")
        zero["zero_sign_changes"]["compact"]["partial"] -= 1
        with self.assertRaises(ValueError):
            replay(damaged)
        damaged = deepcopy(self.ledger)
        damaged["cases"][-1]["verification"]["raw"]["compact"] = damaged["cases"][-1]["tensors"]["compact"]
        with self.assertRaises(ValueError):
            replay(damaged)
