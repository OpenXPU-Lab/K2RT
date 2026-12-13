# SPDX-License-Identifier: Apache-2.0
"""Boundary controls for resident warm/cold placement decisions."""

import unittest

from .crossover17 import ORDER, REJECTED_PROGRAM, REJECTED_SDK, REJECTED_WORKER, admit, bind, calibrate, route


def rows(durations=((30, 20),(100, 10),(100, 10),(30, 20))):
    return [dict(route=name, wall_ns=setup+3*warm, waves=[dict(begin_ns=1, end_ns=1+warm)]*3)
            for name,(setup,warm) in zip(ORDER,durations,strict=True)]


class CrossoverTests(unittest.TestCase):
    def test_cold_tie_is_not_a_crossover_and_warm_bootstrap_is_separate(self):
        policy = calibrate(rows(), sdk=True)
        self.assertEqual(policy["cold_first_replica_at"], 8)
        self.assertEqual(route(policy, 7), "pd0")
        self.assertEqual(route(policy, 8), "replicas")
        self.assertEqual(route(policy, 1, resident=True), "replicas")

    def test_each_order_must_cross_independently(self):
        policy = calibrate(rows(((30, 20), (90, 10), (140, 10), (30, 20))), sdk=True)
        self.assertEqual(policy["cold_first_replica_at"], 12)
        disputed = calibrate(rows(((30, 20), (90, 10), (140, 20), (30, 20))), sdk=True)
        self.assertIsNone(disputed["cold_first_replica_at"])
        self.assertEqual(route(disputed, 16, resident=True), "pd0")

    def test_mock_and_unsupported_horizon(self):
        policy = calibrate(rows(), sdk=False)
        self.assertEqual(route(policy, 16), "pd0")
        with self.assertRaisesRegex(ValueError, "horizon"):
            route(policy, 17)
        corrupted = rows()
        corrupted[0]["waves"].pop()
        with self.assertRaisesRegex(ValueError, "timing boundary"):
            calibrate(corrupted, sdk=True)

    def test_bound_portfolio_executes_frozen_choice(self):
        key = dict(backend="sdk", platform={"type": "synthetic"}, shape=[32, 896], arena=4096,
                   budget={"pd0":{"granted_bytes":[3072, 0]}})
        policy = calibrate(rows(), sdk=True)
        for horizon, resident, expected in ((7,False,"pd0"), (8,False,"replicas"), (1,True,"replicas")):
            result = bind(key, policy, horizon, "0"*64, resident=resident)
            self.assertEqual(result["route"], expected)
            self.assertEqual(result["portfolio"]["recipe"], expected)

    def test_rejected_sdk_never_builds_an_ordinary_plan(self):
        key = dict(backend="sdk", program=REJECTED_PROGRAM, platform={
            "files":{"k2rt-tensor-worker":REJECTED_WORKER}, "libxpuapi.so":{"sha256":REJECTED_SDK}})
        with self.assertRaisesRegex(ValueError, "FP32 holdout"):
            bind(key, calibrate(rows(),sdk=True), 12, "0"*64)
        admit(key, diagnostic=True)


if __name__ == "__main__":
    unittest.main()
