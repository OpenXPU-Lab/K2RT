# SPDX-License-Identifier: Apache-2.0
"""The paired replay must reject common evidence corruption."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from .replay import replay


class PairedEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[2] / "docs/research/hpc-four.json"
        cls.doc = json.loads(path.read_bytes())

    def test_screen_and_confirmation(self):
        rows = replay(self.doc)
        self.assertEqual(len(rows), 15)
        self.assertEqual(sum(r.get("confirmed", False) for r in rows), 6)
        self.assertEqual(sum(r.get("screened", False) for r in rows), 3)
        row, = (r for r in rows if r["id"] == "fourconfirm01/four-q-16-pd0")
        self.assertAlmostEqual(row["ratio"], 1.5848, places=4)
        self.assertLess(row["ci95"][0], row["ratio"])
        self.assertGreater(row["ci95"][1], row["ratio"])

    def test_reject(self):
        for rewrite in (lambda c: c["trials"].pop(),
                        lambda c: c["trials"][0].__setitem__(3, -1),
                        lambda c: c["trials"][2].__setitem__(2, 0),
                        lambda c: c["trials"][5].__setitem__(0, 99),
                        lambda c: c["trials"][3].__setitem__(1, "Z"),
                        lambda c: c.__setitem__("transfer_bytes_in_trials", 8),
                        lambda c: c.__setitem__("waits", 2),
                        lambda c: c["queues"][1].__setitem__(0, 1),
                        lambda c: c["relative_l2"].__setitem__(0, 0.1),
                        lambda c: c["relative_l2"].__setitem__(0, float("nan")),
                        lambda c: c.__setitem__("stage", "confirm")):
            doc = deepcopy(self.doc)
            rewrite(doc["cases"][0])
            with self.assertRaises(ValueError):
                replay(doc)
