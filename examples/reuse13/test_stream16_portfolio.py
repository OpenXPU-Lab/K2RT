# SPDX-License-Identifier: Apache-2.0
"""Checks for the measured fixed-trajectory stream16 offers."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .stream16_portfolio import RECORD, calibrated_rows, choose, verify_lowered


ROOM = (4_000_000_000, 2_000_000_000)


class Stream16Portfolio(unittest.TestCase):
    def test_selects_verified_whole_request_and_allows_control_replay(self):
        _, rows = calibrated_rows()
        selection = choose(ROOM)
        self.assertEqual(selection["lowering"]["recipe"], "reuse")
        self.assertEqual(selection["selection"]["score_ns"], rows["reuse"]["request_wall_ns"])
        self.assertEqual(selection["samples_per_recipe"], 1)
        for recipe in rows:
            self.assertEqual(choose(ROOM, recipes=(recipe,))["lowering"]["graph"], rows[recipe]["command_binding"])

    def test_rejects_wrong_hardware_capacity_and_calibration(self):
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            choose((1, 1))
        with self.assertRaisesRegex(ValueError, "no calibrated route"):
            choose(ROOM, hardware="0" * 64)
        with TemporaryDirectory() as folder:
            altered = Path(folder) / "calibration.json"
            data = json.loads(RECORD.read_bytes())
            reuse = next(row for row in data["models"] if row["scope"] == "reuse")
            reuse["arms"]["reuse"]["request_wall_ns"] -= 1
            altered.write_text(json.dumps(data), encoding="ascii")
            with self.assertRaisesRegex(ValueError, "calibration digest mismatch"):
                choose(ROOM, path=altered)

    def test_rejects_different_command_binding(self):
        decision = choose(ROOM)
        binding = decision["lowering"]["graph"]
        with patch("examples.reuse13.stream16_portfolio.plan_binding", return_value=binding):
            verify_lowered(decision, {})
            with self.assertRaisesRegex(ValueError, "actual graph commands changed"):
                verify_lowered(decision, {}, calls=((),))
        altered = dict(binding, commands=["0" * 64, *binding["commands"][1:]])
        with patch("examples.reuse13.stream16_portfolio.plan_binding", return_value=altered):
            with self.assertRaisesRegex(ValueError, "binding differ"):
                verify_lowered(decision, {})


if __name__ == "__main__":
    unittest.main()
