# SPDX-License-Identifier: Apache-2.0
"""Check public precision evidence, exact inventories and contract mutations."""

from copy import deepcopy
import json
from pathlib import Path
import unittest

from .precision import GROUPED, NATIVE, SIMD, W12, replay, validate


def read(profile):
    root = Path(__file__).resolve().parents[2] / "docs/research"
    return json.loads((root / f"hpc-precision-{profile}.json").read_bytes())


class PrecisionLedger(unittest.TestCase):
    def test_complete_confirmations_and_grouped_screen(self):
        for profile, cases, processes, readbacks, issued in (
            ("long", 4, 976, 3220, 2244), ("native16", 4, 976, 3416, 2440), ("grouped", 2, 102, 374, 272),
        ):
            with self.subTest(profile=profile):
                doc = read(profile)
                results = replay(doc)
                self.assertEqual(len(results), cases)
                self.assertEqual(sum(len(c["trials"]) for c in doc["cases"]), processes)
                self.assertEqual(sum(c["readbacks"] for c in doc["cases"]), readbacks)
                self.assertEqual(sum(sum(map(sum, c["queues"])) for c in doc["cases"]), issued)
                for case, row in zip(doc["cases"], results, strict=True):
                    self.assertTrue(row["statistics"])
                    self.assertEqual(case["sampled_hbm_bytes"][1 - case["pd"]], 0)
                    self.assertEqual(case["weight_representation_count"], 3)
                    for pair in row["statistics"].values():
                        self.assertEqual(pair["n_by_order"], {"AB": row["pairs_per_order"], "BA": row["pairs_per_order"]})

    def test_accuracy_and_direct_grouped_pair_change_selection(self):
        old, grouped = read("native16"), read("grouped")
        expected = {c["projection"]: c for c in old["cases"] if c["pd"] == 0}
        for case, row in zip(grouped["cases"], replay(grouped), strict=True):
            prior = expected[case["projection"]]
            for key in ("input_sha256", "source_weight_sha256", "oracle_sha256"):
                self.assertEqual(case[key], prior[key])
            self.assertEqual(case["outputs"][GROUPED], prior["outputs"][SIMD])
            self.assertEqual(case["accuracy"][GROUPED], prior["accuracy"][SIMD])
            self.assertEqual(case["outputs"][NATIVE], prior["outputs"][NATIVE])
            self.assertLess(case["accuracy"][NATIVE]["relative_l2"], case["accuracy"][GROUPED]["relative_l2"])
            direct = row["statistics"][f"{GROUPED}-vs-{NATIVE}"]
            self.assertLess(max(direct["median_by_order"].values()), 1)
            self.assertLess(direct["stratified_pair_bootstrap_95pct"][1], 1)
            self.assertIn(f"{W12}-vs-{NATIVE}", row["statistics"])

    def test_reject_structural_mutations(self):
        baseline = read("native16")
        edits = (
            lambda d: d.pop("scope"),
            lambda d: d.update(provider_sha256="0" * 64),
            lambda d: d["cases"][0].pop("accuracy"),
            lambda d: d["cases"][0].pop("outputs"),
            lambda d: d["cases"][0].pop("images"),
            lambda d: d["cases"][0]["images"].update(k2rt_hpc_native16="0" * 64),
            lambda d: d["cases"][0].update(shape=[1, 2048, 2048, 2176]),
            lambda d: d["cases"][0].update(oracle_sha256="0" * 64),
            lambda d: d["cases"][0].update(arena_bytes=83886080),
            lambda d: d["cases"][0]["resident"][NATIVE].update(resident_weight_bytes=1),
            lambda d: d["cases"][0].update(weight_representation_count=4),
            lambda d: d["cases"][0]["outputs"][NATIVE].pop("peak.bin"),
            lambda d: d["cases"][0]["accuracy"][NATIVE].update(relative_l2=0.002),
            lambda d: d["cases"][0]["schedules"]["native"].__setitem__(3, 2),
            lambda d: d["cases"][0]["trials"].pop(),
            lambda d: d["cases"][0]["trials"][4].__setitem__(2, "diag"),
            lambda d: d["cases"][0]["trials"][4].__setitem__(5, 0),
            lambda d: d["cases"][0].update(readbacks=0),
            lambda d: d["cases"][0].update(timed_transfer_bytes=64),
            lambda d: d["cases"][0]["queues"][1].__setitem__(0, 1),
            lambda d: d["cases"][0]["sampled_hbm_bytes"].__setitem__(0, 131072 * d["cases"][0]["sampled_hbm_bytes"][0]),
            lambda d: d["cases"].pop(),
            lambda d: d["windows"].update(unauthorized=d["windows"]["window-1"]),
        )
        for i, mutate in enumerate(edits):
            with self.subTest(index=i):
                changed = deepcopy(baseline)
                mutate(changed)
                with self.assertRaises(ValueError):
                    replay(changed)

    def test_reject_plausible_changes_by_published_content_identity(self):
        for mutate in (
            lambda d: d["cases"][0]["outputs"][NATIVE].update(f32="b" * 64),
            lambda d: d["cases"][0]["trials"][-1].__setitem__(6, d["cases"][0]["trials"][-1][6] + 1),
            lambda d: d["cases"][0]["accuracy"][NATIVE].update(relative_l2=0),
            lambda d: d["windows"]["window-1"].update(receipt_sha256="f" * 64),
        ):
            doc = read("native16")
            mutate(doc)
            validate(doc)
            with self.assertRaisesRegex(ValueError, "changed precision evidence"):
                replay(doc)
