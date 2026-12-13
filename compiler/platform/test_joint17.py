# SPDX-License-Identifier: Apache-2.0
"""CPU controls for the three-route, two-order wave selector."""

import unittest

from .joint17 import ORDERS, choose
from .crossover17 import REJECTED_PROGRAM, REJECTED_SDK, REJECTED_WORKER


def fixture(times, backend="sdk"):
    key = dict(backend=backend, shape=[32, 896], arena=64 << 20, platform={"id": "synthetic"},
               budget={"pd0": {"granted_bytes": [54394880, 0]},
                       "rows": {"granted_bytes": [53346304, 53346304]}})
    arms = [dict(route=route, begin_ns=100, end_ns=100+time, requests=[None]*16)
            for route, time in zip(ORDERS, times, strict=True)]
    return key, arms


class Joint17Tests(unittest.TestCase):
    def test_dual_replica_and_rows_can_both_win_when_agreed(self):
        for times, winner in (((37, 30, 17, 16, 29, 36), "replicas"), ((37, 18, 25, 26, 19, 40), "rows")):
            key, arms = fixture(times)
            result = choose(key, arms, 16, "a"*64)
            self.assertEqual(result["route"], winner)
            self.assertEqual(result["portfolio"]["recipe"], winner)
            self.assertEqual(result["portfolio"]["score_ns"], max(result["measurements_ns"][winner]))
            self.assertEqual(result["admitted"], ["pd0", "rows", "replicas"])

    def test_disagreement_and_tie_fall_back_to_single_owner(self):
        for times in ((37, 18, 25, 17, 19, 40), (37, 18, 25, 19, 19, 40)):
            key, arms = fixture(times)
            result = choose(key, arms, 16, "a"*64)
            self.assertEqual(result["route"], "pd0")
            self.assertEqual(result["admitted"], ["pd0"])

    def test_mock_timing_and_wrong_denominator_are_not_admitted(self):
        key, arms = fixture((37, 30, 17, 16, 29, 36), backend="mock")
        self.assertIsNone(choose(key, arms, 16, "a"*64)["portfolio"])
        with self.assertRaisesRegex(ValueError, "extent and order"):
            choose(key, arms, 13, "a"*64)
        arms[0]["route"] = "rows"
        with self.assertRaisesRegex(ValueError, "extent and order"):
            choose(key, arms, 16, "a"*64)

    def test_no_fallback_without_capacity(self):
        key, arms = fixture((37, 30, 17, 16, 29, 36))
        key["arena"] = 1
        with self.assertRaisesRegex(ValueError, "fallback"):
            choose(key, arms, 16, "a"*64)

    def test_known_sdk_cannot_use_an_unreviewed_wave(self):
        key, arms = fixture((37, 30, 17, 16, 29, 36))
        key.update(program=REJECTED_PROGRAM, platform={"files":{"k2rt-tensor-worker":REJECTED_WORKER},
                                                       "libxpuapi.so":{"sha256":REJECTED_SDK}})
        with self.assertRaisesRegex(ValueError, "reviewed inputs"):
            choose(key, arms, 16, "a"*64, wave_scope=[["different input"], ["different reference"]])


if __name__ == "__main__":
    unittest.main()
