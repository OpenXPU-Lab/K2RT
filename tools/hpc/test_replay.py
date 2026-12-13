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

    def test_complete_inventory(self):
        for key in self.doc["cases"][0]:
            data = deepcopy(self.doc)
            for case in data["cases"]:
                case.pop(key, None)
            with self.subTest(missing=key), self.assertRaises(ValueError):
                replay(data)
        for rewrite in (lambda d: d["cases"].pop(4),
                        lambda d: d["cases"][4]["images"].update(k2rt_multi17_four_pack="a" * 64),
                        lambda d: d["cases"][4]["outputs"].update(ordered="b" * 64),
                        lambda d: d["cases"][4]["commands"].reverse(),
                        lambda d: d["cases"][4].update(readbacks=51),
                        lambda d: d["cases"][4].update(sampled_hbm_bytes=[5373952 * 131072, 0]),
                        lambda d: d["cases"][4]["shape"].__setitem__(3, 2176),
                        lambda d: d["cases"][4]["hbm_trace"].clear(),
                        lambda d: d["cases"][4]["hbm_trace"][0].__setitem__(1, 1 << 35),
                        lambda d: d["windows"]["fourconfirm01"].update(receipt_sha256="b" * 64)):
            data = deepcopy(self.doc)
            rewrite(data)
            with self.assertRaises(ValueError):
                replay(data)

    def test_samples_are_already_bytes(self):
        for row in self.doc["cases"]:
            if row["window"] != "fourconfirm01":
                continue
            expected = {"q": 5373952, "down": 14417920, "hold": 11534336}[row["kind"]]
            self.assertEqual(row["sampled_hbm_bytes"][row["pd"]], expected)
            self.assertEqual(row["sampled_hbm_bytes"][1 - row["pd"]], 0)
            self.assertEqual(expected, max(v[1 + row["pd"]] for v in row["hbm_trace"]))
