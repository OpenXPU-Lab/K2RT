# SPDX-License-Identifier: Apache-2.0
"""Gate the published observations, capacity and capability-bound portfolio."""

from copy import deepcopy
import json
from pathlib import Path
from unittest import TestCase

from examples.kl1_v04.fast16_review import replay
from examples.kl1_v04.fast16_portfolio import CAPABILITIES, choose, trusted_calibration


ROOT = Path(__file__).resolve().parents[2] / "docs/research"
SEED = "e5b2352cf29b613781bed7f01ca28e76d056ae402e5b8ed0d1c7396a3d7c0427"
TOPOLOGY = "b24ea5ada5bdd6afddb97781c66ff46fe74f6934ba7ef393f566516fb25360f7"


class Fast16PortfolioTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evidence = json.loads((ROOT / "fast16-abba.json").read_bytes())
        cls.calibration = trusted_calibration(ROOT / "fast16-topology.json", TOPOLOGY)

    def test_capacity_selects_measured_implementations(self):
        for budget, name in (((4_500_000_000, 3_000_000_000), "head6-dual"),
                             ((5_200_000_000, 3_000_000_000), "head6-dual-siblings"),
                             ((7_200_000_000, 1), "head6-dual-one")):
            with self.subTest(budget=budget):
                result = choose(self.calibration, budget, calibration_sha256=TOPOLOGY)
                self.assertEqual(result["recipe"], name)
                self.assertEqual(result["calibration_file_sha256"], TOPOLOGY)

    def test_every_arm_refuses_a_failed_output(self):
        self.assertEqual(len(replay(self.evidence)), 6)
        for index in range(6):
            with self.subTest(arm=index):
                altered = deepcopy(self.evidence)
                altered["rows"][index]["calls"][0]["top1"] = False
                with self.assertRaisesRegex(ValueError, "FP64 gate"):
                    replay(altered)

    def test_contract_capability_and_capacity_refuse_unqualified_routes(self):
        for options in (dict(capabilities=CAPABILITIES - {"sdnn"}),
                        dict(contracts=frozenset(("fp32-bitwise",)))):
            with self.assertRaisesRegex(ValueError, "no calibrated route"):
                choose(self.calibration, (7_200_000_000, 3_000_000_000), calibration_sha256=TOPOLOGY, **options)
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            choose(self.calibration, (4_000_000_000, 3_000_000_000), calibration_sha256=TOPOLOGY)

    def test_valid_but_untrusted_and_mismatched_pins_refused(self):
        with self.assertRaisesRegex(ValueError, "expected digest"):
            trusted_calibration(ROOT / "fast16-topology.json", SEED)
        with self.assertRaisesRegex(ValueError, "outside the published trust set"):
            trusted_calibration(ROOT / "fast16-topology.json", "0" * 64)
        forged = deepcopy(self.calibration)
        forged["candidates"][0]["request_ns"][0] += 1
        with self.assertRaisesRegex(ValueError, "differs from the published trust set"):
            choose(forged, (7_200_000_000, 3_000_000_000), calibration_sha256=TOPOLOGY)
