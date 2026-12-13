# SPDX-License-Identifier: Apache-2.0
"""Replay every paged attention, RMS and SIMD study and reject counterexamples."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from .replay import replay as paired
from .rounds import measure, replay


def load(name):
    return json.loads((Path(__file__).resolve().parents[2] / "docs/research" / f"hpc-{name}.json").read_bytes())


class VectorExperiments(unittest.TestCase):
    def test_paired(self):
        for name, cases, trials in (("vector", 33, 1182), ("many", 24, 624)):
            doc = load(name)
            self.assertEqual(len(paired(doc)), cases)
            self.assertEqual(sum(len(c["trials"]) for c in doc["cases"]), trials)

    def test_multivariant(self):
        for name, cases, trials in (("transfer", 26, 1410), ("dot", 12, 1368), ("rmspeak", 18, 1474)):
            doc = load(name)
            rows = replay(doc)
            self.assertEqual(len(rows), cases)
            self.assertEqual(sum(len(c["trials"]) for c in doc["cases"]), trials)
            for c, row in zip(doc["cases"], rows, strict=True):
                if c["stage"] != "confirm":
                    continue
                if name == "dot":
                    self.assertTrue(row["ratios"]["AD"]["positive"])
                    self.assertGreater(row["ratios"]["AF"]["ratio"], row["ratios"]["AD"]["ratio"])
                if name == "rmspeak":
                    self.assertTrue(row["ratios"]["CE"]["positive"])
                    self.assertLess(row["ns"]["E"], 110000)
            doc["cases"].pop()
            with self.assertRaises(ValueError):
                replay(doc)

    def test_reject_timing_coverage_and_execution_changes(self):
        original = load("dot")["cases"][-1]
        for edit in (lambda c: c["trials"].pop(), lambda c: c["trials"][2].__setitem__(2, 0),
                     lambda c: c.update(waits=0), lambda c: c["trials"][0].__setitem__(0, 1),
                     lambda c: c.update(first=c["first"][::-1]), lambda c: c.update(readbacks=1),
                     lambda c: c.update(transfer_bytes_in_trials=4), lambda c: c["queues"][0].__setitem__(0, 10),
                     lambda c: c["images"].update(dot="0" * 64), lambda c: c.update(pd=False),
                     lambda c: c["shape"].__setitem__(0, True), lambda c: c.update(shift=7),
                     lambda c: c["outputs"]["D"].update(scratch="0" * 64),
                     lambda c: c["outputs"]["F"].update(output="0" * 64),
                     lambda c: c["accuracy"]["D"].update(max_abs=1e-3)):
            changed = deepcopy(original)
            edit(changed)
            with self.assertRaises(ValueError):
                measure(changed)

    def test_reject_peak_and_pack_changes(self):
        data = load("rmspeak")["cases"]
        fallback, = (c for c in data if c["sample"] == "gen-boundary")
        differing, = (c for c in data if c["sample"] == "gen-safe")
        packed = next(c for c in load("transfer")["cases"] if c["kind"] == "simd")
        for original, edit in ((fallback, lambda c: c.update(peak_states=["certified"] * 2)),
                               (differing, lambda c: c.update(unlike=0)),
                               (differing, lambda c: c["outputs"]["E"].update(metadata="1" * 64)),
                               (packed, lambda c: c["outputs"]["C"].update(codes="0" * 64)),
                               (packed, lambda c: c["outputs"]["B"].update(peak="1" * 64))):
            changed = deepcopy(original)
            edit(changed)
            with self.assertRaises(ValueError):
                measure(changed)
