# SPDX-License-Identifier: Apache-2.0
"""Replay independent hardware bindings without importing private assets."""
import hashlib
import json
from pathlib import Path
import unittest

from examples.kl1_v04 import portfolio_compare as joint


class JointHoldout(unittest.TestCase):
    def test_published_windows(self):
        doc = Path(__file__).resolve().parents[2] / "docs/research/portfolio16-check.json"
        raw = doc.read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(),
                         "7d1230d053131f201db45de8e1cced2fafc7df93565f4281943174407f1f2061")
        compact = joint.compact_calibration()
        folded = joint.trusted_calibration(joint.FOLDED, joint.FOLDED_SHA256)
        outputs = {r["recipe"]:r["evidence"]["output_pins"] for r in folded["candidates"]}
        outputs.update({r["recipe"]:[p["sha256"] for p in r["fp64"]] for r in compact["compact_rows"]})
        data = json.loads(raw)
        self.assertEqual({r["recipe"] for r in data}, {"head6-dual-siblings","compact-reuse"})
        for row in data:
            choice = joint.choose(row["budget"], joint.ARITHMETIC)
            self.assertEqual(choice["recipe"],row["recipe"])
            self.assertEqual(choice["decision_sha256"],row["decision"])
            self.assertEqual(joint.digest(choice),row["staged_decision_sha256"])
            binding = choice["selection"]["binding"]
            self.assertEqual(binding["provider_sha256"],row["native"])
            self.assertEqual(binding.get("commands",binding.get("command_sha256")),row["commands"])
            self.assertEqual(row["results"],outputs[row["recipe"]])
            self.assertEqual(len(row["results"]),18)
            self.assertEqual(row["ordered_top5"],18)
            self.assertTrue(len(row["relative_l2"]) == 18 and all(0 <= e <= .001 for e in row["relative_l2"]))
            self.assertTrue(all(0 < x <= y for x,y in zip(row["peak_by_pd"],row["budget"],strict=True)))
            self.assertFalse(row["cpu_operator_fallback"])
            self.assertTrue(row["clean_close"])
            self.assertEqual(row["physical"],[14154,3030] if row["recipe"]=="compact-reuse" else [20556,3132])
            self.assertEqual(len(row["requests_ns"]),3)
            for wall, prefill, decode, first in row["requests_ns"]:
                self.assertTrue(0 < prefill <= first <= wall and decode > 0 and prefill + decode <= wall)
