# SPDX-License-Identifier: Apache-2.0
"""Check independent activation controls and held-out W17 calibration."""
import json
from pathlib import Path
import unittest

from .replay import replay
from .evidence import validate


def read(key):
    root = Path(__file__).resolve().parents[2] / "docs/research"
    return json.loads((root / ("hpc-" + key + ".json")).read_bytes())


class ActivationLedger(unittest.TestCase):
    def test_pack_and_product(self):
        doc = read("exact")
        rows = replay(doc)
        self.assertEqual(len(rows), 47)
        self.assertEqual(sum(r.get("confirmed", False) for r in rows), 24)
        self.assertEqual(sum(len(c["trials"]) for c in doc["cases"]), 1616)
        self.assertEqual(sum(c["readbacks"] for c in doc["cases"]), 3952)
        for c in doc["cases"]:
            m, g, shift = c["spec"]["scalars"]
            if c["stage"] == "confirm":
                self.assertEqual(shift, {1: {64: 5, 128: 3, 192: 3}, 4: {64: 3, 128: 2, 192: 1}}[m][g])
            self.assertEqual(c["commands"], [2, 2] if "product" in c["spec"] else [1, 1])

    def test_full_w17_calibration(self):
        doc = read("match17")
        rows = replay(doc)
        self.assertEqual(len(rows), 15)
        self.assertEqual(sum(r.get("confirmed", False) for r in rows), 10)
        self.assertEqual(sum(c["readbacks"] for c in doc["cases"]), 600)
        samples = {}
        for c in doc["cases"]:
            kind, pd = c["kind"], c["pd"]
            self.assertEqual(c["shape"][1], c["shape"][3])
            self.assertEqual(c["commands"], [4, 2])
            if c["stage"] == "screen":
                samples[kind] = c["input_sha256"], c["source_weight_sha256"]
            else:
                self.assertNotEqual(samples[kind][0], c["input_sha256"])
                self.assertEqual(samples[kind][1], c["source_weight_sha256"])
                self.assertEqual(sum(c["queues"][pd]), 156)
                self.assertEqual(c["sampled_hbm_bytes"][pd], {"kv": 1966080, "realq": 5373952}.get(kind, 14417920))
                self.assertEqual(c["sampled_hbm_bytes"][1 - pd], 0)
                self.assertLess(max(c["relative_l2"]), 2.31e-6)

    def test_calibration_rejects(self):
        for key, mutate in (
                ("exact", lambda c: c["activation_bytes"].__setitem__(1, 32)),
                ("exact", lambda c: c["spec"]["pack_sha256"].pop()),
                ("exact", lambda c: c["spec"]["scalars"].__setitem__(2, 6)),
                ("match17", lambda c: c["images"].update(k2rt_hpc_exact_pack="0" * 64)),
                ("match17", lambda c: c["shape"].__setitem__(3, 2176)),
                ("match17", lambda c: c.update(weights_bytes=1)),
                ("match17", lambda c: c["scratch_bytes"].update(four=0))):
            doc = read(key)
            mutate(doc["cases"][-1])
            with self.assertRaises(ValueError):
                validate(doc)
