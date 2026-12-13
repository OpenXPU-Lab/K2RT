# SPDX-License-Identifier: Apache-2.0
import copy
import json
from pathlib import Path
import unittest

from .segments import analyze, measure, replay


LEDGER = Path(__file__).resolve().parents[2] / "docs/research/hpc-segments.json"


class SegmentLedgerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.doc = json.loads(LEDGER.read_bytes())

    def row(self, sample, stage):
        return copy.deepcopy(next(c for c in self.doc["cases"] if c["sample"] == sample and c["stage"] == stage))

    def test_published_ledger_replays_and_covers_both_decisions(self):
        rows = replay(self.doc)
        self.assertEqual(len(rows), 20)
        confirm = [r for r in rows if r["stage"] == "confirm"]
        self.assertEqual({(r["case"], r["pd"]) for r in confirm}, {(x, pd) for x in ("tail4099", "tail16381") for pd in (0, 1)})
        for item in confirm:
            self.assertGreater(item["ratios"]["AD"]["ci95"][0], 3)
        for sample in ("one", "hold-one", "four", "hold-four"):
            row = measure(self.row(sample, "screen"))
            self.assertLess(row["ratios"]["AB"]["median"], 1)
            self.assertLess(row["ratios"]["AC"]["median"], 1)

    def test_foreign_queue_and_timing_drift_fail(self):
        queue = self.row("tail4099", "screen")
        queue["issued_after"][1 - queue["pd"]][0] += 1
        with self.assertRaisesRegex(ValueError, "physical queue delta"):
            measure(queue)
        clock = self.row("tail4099", "confirm")
        clock["trials"][5][2] = 0
        with self.assertRaisesRegex(ValueError, "resident timing"):
            measure(clock)
        transfer = self.row("tail4099", "confirm")
        transfer["trials"][0][-1] = 1
        with self.assertRaisesRegex(ValueError, "resident timing"):
            measure(transfer)

    def test_ordered_bytes_and_numeric_bound_fail_independently(self):
        state = self.row("one", "screen")
        state["outputs"]["B"]["canonical_scratch"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "strict ordered state"):
            measure(state)
        error = self.row("tail16381", "confirm")
        error["accuracy"]["D"]["max_abs"] = 0.1
        with self.assertRaises(ValueError):
            measure(error)
        size = self.row("k4096", "screen")
        size["outputs"]["B"]["scratch_bytes"] -= 64
        with self.assertRaisesRegex(ValueError, "readback extent"):
            measure(size)

    def test_missing_cases_and_changed_digest_fail(self):
        incomplete = copy.deepcopy(self.doc)
        incomplete["cases"].pop()
        with self.assertRaisesRegex(ValueError, "window case inventory"):
            analyze(incomplete)
        with self.assertRaisesRegex(ValueError, "unregistered segment ledger"):
            replay(incomplete)
        body = LEDGER.read_text(encoding="ascii")
        for private in ('"hostname"', '"boot_id"', '"pid"', "/home/", "@ROOT@", "d32manyconfirm01", "shardspilot01"):
            self.assertNotIn(private, body)


if __name__ == "__main__":
    unittest.main()
