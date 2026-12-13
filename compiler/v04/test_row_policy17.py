# SPDX-License-Identifier: Apache-2.0
"""Tie published row choices to the measured multi17 component ledger."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from compiler.portfolio import digest
from examples.reuse13.multi17_replay import RECORD, verify_row_profile

from . import multi17, multi17_three, row_policy17
from .paired_graph15 import row_partitions


RESEARCH = Path(__file__).resolve().parents[2] / "docs/research"


def minimum_cost(samples, rows):
    widths = {"single": 1, "pairs": 2, "quad": 4, "three": 2}
    prices = {}
    for arm, values in samples.items():
        width = widths[arm]
        launches = 4 // width
        per_tile = sorted((value + launches - 1) // launches for value in values)
        prices[arm] = (width, per_tile[len(per_tile) // 2])
    best = [0] + [None] * rows
    for covered in range(1, rows + 1):
        reachable = [best[covered - width] + ns for width, ns in prices.values()
                     if covered >= width and best[covered - width] is not None]
        best[covered] = min(reachable, default=None)
    return best[-1], prices


class RowPolicy17Test(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ledger = json.loads(RECORD.read_bytes())
        cls.profiles = {variant: json.loads((RESEARCH / f"rows17-{variant}.json").read_bytes())
                        for variant in ("paired", "three")}

    def test_profiles_reproduce_every_model_observation_without_holdout(self):
        for variant, profile in self.profiles.items():
            with self.subTest(variant=variant):
                self.assertEqual(verify_row_profile(profile, self.ledger),
                                 dict(variant=variant, calibration_cases=12, holdout_cases=2))
                self.assertEqual({entry["pd"] for entry in profile["entries"]}, {0, 1})
                self.assertEqual({tuple(entry["shape"][1:3]) for entry in profile["entries"]},
                                 {(2048, 512), (2048, 2048), (2048, 3840), (2048, 4096), (2048, 6144), (6144, 2048)})
                policy = row_policy17.RowPolicy(profile)
                for pd in (0, 1):
                    with self.assertRaisesRegex(ValueError, "no measured projection"):
                        policy(pd, 6, 2432, 4096)

    def test_profile_rejects_holdout_leak_and_wrong_domain(self):
        ledger = deepcopy(self.ledger)
        calibration = next(row for row in ledger["components"] if row["fixture"] == "model" and row["event"] == "multi17_pass")
        holdout = next(row for row in ledger["components"] if row["fixture"] == "holdout" and row["event"] == "multi17_pass")
        holdout["receipt_sha256"] = calibration["receipt_sha256"]
        with self.assertRaisesRegex(ValueError, "holdout overlap"):
            verify_row_profile(self.profiles["paired"], ledger)

        profile = deepcopy(self.profiles["paired"])
        profile["entries"][0]["pd"] = 2
        with self.assertRaisesRegex(ValueError, "ordered calibration observations"):
            verify_row_profile(profile, self.ledger)
        borrowed = deepcopy(self.profiles["paired"])
        first = borrowed["entries"][0]
        peer = next(row for row in borrowed["entries"] if row["pd"] != first["pd"] and row["shape"] == first["shape"])
        first["samples"] = peer["samples"]
        with self.assertRaisesRegex(ValueError, "ordered calibration observations"):
            verify_row_profile(borrowed, self.ledger)
        policy = row_policy17.RowPolicy(self.profiles["paired"])
        for pd in (-1, 2):
            with self.assertRaisesRegex(ValueError, "no measured projection"):
                policy(pd, 4, 2048, 2048)

    def test_refuses_untrusted_image_hash_and_kernel_payload(self):
        for variant, implementation in (("paired", multi17), ("three", multi17_three)):
            with self.subTest(variant=variant):
                bad = deepcopy(self.profiles[variant])
                label = next(iter(bad["images"]))
                bad["images"][label] = "0" * 64
                with self.assertRaisesRegex(ValueError, "profile image"):
                    verify_row_profile(bad, self.ledger)
                with self.assertRaisesRegex(ValueError, "unknown row calibration or image set"):
                    row_policy17.RowPolicy(bad)
                with TemporaryDirectory() as folder:
                    directory = Path(folder)
                    (directory / "pack.bin").write_bytes(b"untrusted pack")
                    (directory / "product.bin").write_bytes(b"untrusted product")
                    with self.assertRaisesRegex(ValueError, "unexpected .*image pack"):
                        implementation.catalog(directory)

    def test_three_digit_prefill_rejects_mixed_precision_and_odd_rows(self):
        profile = deepcopy(self.profiles["three"])
        profile["entries"][0]["samples"]["pairs"] = [1, 1, 1, 1]
        with self.assertRaisesRegex(ValueError, "ordered calibration observations"):
            verify_row_profile(profile, self.ledger)
        with self.assertRaisesRegex(ValueError, "unknown row calibration"):
            row_policy17.RowPolicy(profile)

        policy = row_policy17.RowPolicy(self.profiles["three"])
        with self.assertRaisesRegex(ValueError, "three-digit tail"):
            policy(0, 7, 2048, 2048)
        part = SimpleNamespace(owner=0, n=2048, k=2048)
        command = SimpleNamespace(arguments=(None, None, None, 2048, 2048, 4, 2048))
        for width in (1, 4):
            with self.assertRaisesRegex(ValueError, "requires two tokens"):
                tuple(row_partitions(command, ((part, 0),), lambda *_: width, "three"))
        self.assertEqual([item[-1] for item in row_partitions(command, ((part, 0),), policy, "three")], [2, 2])
        padded = SimpleNamespace(arguments=(*command.arguments[:-1], 2176))
        with self.assertRaisesRegex(ValueError, "unmeasured projection pitch"):
            tuple(row_partitions(padded, ((part, 0),), policy, "three"))
        odd = SimpleNamespace(arguments=(*command.arguments[:5], 7, 2048))
        with self.assertRaisesRegex(ValueError, "odd prefill tile"):
            tuple(row_partitions(odd, ((part, 0),), policy, "three"))

    def test_real_plans_match_independent_minimum_cost_for_all_domains(self):
        for variant, profile in self.profiles.items():
            policy = row_policy17.RowPolicy(profile)
            measured = {}
            for entry in profile["entries"]:
                _, k, n, _ = entry["shape"]
                pd = entry["pd"]
                for rows in ((2, 4, 6, 8, 28) if variant == "three" else (1, 2, 3, 4, 5, 7, 8, 28)):
                    tile = policy(pd, rows, n, k)
                    self.assertIn(tile, (1, 2, 4))
                    measured[pd, rows, n, k] = entry
            for region in policy.report()["regions"]:
                key = tuple(region[field] for field in ("pd", "remaining", "n", "k"))
                entry = measured.pop(key)
                cost, prices = minimum_cost(entry["samples"], region["remaining"])
                tiles = [prices[arm] for arm in region["recipes"]]
                self.assertEqual(region["score_ns"], cost)
                self.assertEqual(sum(length for length, _ in tiles), region["remaining"])
                self.assertEqual(sum(price for _, price in tiles), cost)
                self.assertEqual(region["tile"], tiles[0][0])
                self.assertEqual(region["proofs"], [entry["report_sha256"]] * len(tiles))
            self.assertFalse(measured)

    def test_dynamic_program_does_not_greedily_force_the_largest_tile(self):
        profile = deepcopy(self.profiles["paired"])
        entry = profile["entries"][0]
        profile["entries"] = [dict(entry, samples={"single": [124] * 6, "pairs": [64] * 6, "quad": [80] * 6})]
        with self.assertRaisesRegex(ValueError, "unknown row calibration"):
            row_policy17.RowPolicy(profile)
        # Scope the synthetic prices to this test. The real trust table never accepts them.
        with patch.dict(row_policy17.PROFILES, {"paired": digest(profile)}):
            policy = row_policy17.RowPolicy(profile)
            _, k, n, _ = entry["shape"]
            self.assertEqual(policy(entry["pd"], 4, n, k), 2)
            result, = policy.report()["regions"]
            self.assertEqual(result["recipes"], ["pairs", "pairs"])
            self.assertEqual(result["score_ns"], 64)
            with self.assertRaisesRegex(ValueError, "no measured projection"):
                policy(1 - entry["pd"], 4, n, k)

    def test_target_identity(self):
        grants = [dict(pd=i, ordinal=i, pci=256, model=0) for i in range(2)]
        root = Path("sys")
        card = root / "bus/pci/devices/0000:01:00.0"
        version = root / "module/kunlun/srcversion"
        files = {card / "vendor": "0x1d22", card / "device": "0x3684",
                 version: "8CF75387174F7A3E77321BC"}

        def resolve_driver(path, strict=False):
            self.assertTrue(strict)
            self.assertEqual(path, card / "driver")
            return root / "bus/pci/drivers/kunlun"

        with patch.object(Path, "resolve", resolve_driver), patch.object(Path, "read_text", lambda p: files[p]):
            verify = row_policy17.check_target
            verify(grants, row_policy17.GRAPH_NATIVE, root)
            with self.assertRaisesRegex(ValueError, "library"):
                verify(grants, "0"*64, root)
            with self.assertRaisesRegex(ValueError, "grants"):
                verify([grants[0], dict(grants[1], pci=512)], row_policy17.GRAPH_NATIVE, root)
            files[version] = "unexpected"
            with self.assertRaisesRegex(ValueError, "driver"):
                verify(grants, row_policy17.GRAPH_NATIVE, root)
