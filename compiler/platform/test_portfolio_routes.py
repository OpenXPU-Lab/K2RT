# SPDX-License-Identifier: Apache-2.0
"""Offline controls for the v1 route gates and the opt-in portfolio adapter."""

from copy import deepcopy
import json
from math import prod
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import portfolio_routes, routes


def sample(arm_cost=(7, 4, 5, 8), *, backend="sdk", export=None):
    # Synthetic receipts exercise the gates without creating an SDK context.
    key = dict(backend=backend, shape=[4, 8], arena=4096, handles=2, nodes=1,
               platform=dict(files={"k2rt-tensor-worker": "synthetic"}),
               reference=["f"*64]*4,
               budget={
                   "pd0": dict(fits=True, granted_bytes=[4096, 0], weight_h2d_once=[64, 0],
                               input_h2d_each=[128, 0], output_d2h_each=[128, 0]),
                   "rows": dict(fits=True, granted_bytes=[2048, 2048], weight_h2d_once=[64, 64],
                                input_h2d_each=[64, 64], output_d2h_each=[64, 64]),
               })
    if export is not None:
        key = export
    arms = []
    for i, (route, duration) in enumerate(zip(routes.MODES, arm_cost, strict=True)):
        model = key["budget"][route]
        active = 1 if route == "pd0" else 2

        def state(n, released=False):
            owners = []
            for p in range(2):
                busy = p < active
                owner = (i*2+p+1)*busy
                capacity = key["arena"]*busy
                owners.append(dict(pd=p, status=0, sdk=0, pid=owner, generation=owner, stream=owner,
                                   capacity=capacity, peak_bytes=model["granted_bytes"][p],
                                   granted=key["handles"]*busy, free_bytes=capacity, largest_free=capacity,
                                   h2d_bytes=model["weight_h2d_once"][p]+n*model["input_h2d_each"][p],
                                   d2h_bytes=n*model["output_d2h_each"][p], waits=n*busy, launches=n*busy*key["nodes"]))
            handles = 0 if released else key["handles"]
            return dict(failed=0, handles=handles, storages=handles, graphs=n, nodes=n*key["nodes"], pd=owners)

        begin = 10000*(i+1)
        requests = [dict(begin=begin+20+j*20, graph_begin=begin+21+j*20,
                         graph_end=begin+22+j*20, end=begin+20+j*20+duration,
                         after=state(j+1), reference=key["reference"][j], elements=prod(key["shape"]),
                         max_normalized_error=0, output=str(j)*64) for j in range(4)]
        arms.append(dict(index=i, pair=i//2, route=route, closed=True, begin=begin,
                         end=requests[-1]["end"]+2, loaded=state(0), released=state(4, True),
                         requests=requests))
    return key, dict(key=deepcopy(key), version=1, arms=arms)


class TestPortfolioRoutes(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.profile = Path(folder.name)/"profile.json"

    def replay(self, key, profile, objective="batch", pin=None):
        raw = json.dumps(profile).encode()
        self.profile.write_bytes(raw)
        return portfolio_routes.replay(key, self.profile, pin or routes.digest(raw), objective)

    def test_original_and_packaged_entry_choose_once(self):
        from compiler.portfolio import Registry
        key, profile = sample()
        original = Registry.choose
        with patch.object(Registry,"choose",autospec=True,side_effect=original) as choose:
            self.assertEqual(routes.choose(key,profile)["route"],"rows")
            self.assertEqual(choose.call_count,1)
            self.assertEqual(self.replay(key,profile)["route"],"rows")
            self.assertEqual(choose.call_count,2)
            plain = routes.replay(key,self.profile,routes.digest(self.profile.read_bytes()),"batch")
            self.assertEqual(plain["route"],"rows")
            self.assertNotIn("portfolio",plain)
            self.assertEqual(routes.choose(key)["route"],"pd0")
            self.assertEqual(routes.choose(*sample(backend="mock"))["route"],"pd0")
            self.assertEqual(choose.call_count,3)

    def test_explicit_empty_replay_never_takes_cold_default(self):
        key,_ = sample()
        self.profile.write_bytes(b"null")
        for entry in (routes.replay,portfolio_routes.replay):
            with self.assertRaisesRegex(ValueError,"missing route measurements"):
                entry(key,self.profile,routes.digest(b"null"),"batch")

    def test_redacted_replay_cannot_supply_a_live_platform(self):
        key,profile = sample()
        with self.assertRaisesRegex(ValueError,"archived calibration"):
            routes.choose(key,profile,archive="a"*64)
        del key["platform"]
        del profile["key"]["platform"]
        with self.assertRaisesRegex(ValueError,"missing SDK platform"):
            self.replay(key,profile)
        with self.assertRaisesRegex(ValueError,"missing SDK platform"):
            routes.choose(key,profile)
        self.assertEqual(routes.choose(key,profile,archive="a"*64)["route"],"rows")

    def test_both_orders_are_ranked_with_exact_integer_samples(self):
        for durations, route in (((7, 4, 5, 8), "rows"), ((4, 7, 6, 5), "pd0")):
            key, profile = sample(durations)
            for objective in ("batch", "warm", "cold"):
                with self.subTest(route=route, objective=objective):
                    found = self.replay(key, profile, objective)
                    self.assertEqual(found["route"], route)
                    evidence = found["portfolio"]
                    self.assertEqual(evidence["admitted"], ["pd0", "rows"])
                    self.assertEqual(evidence["plan"]["recipe"], route)
                    self.assertEqual(evidence["plan"]["score_ns"], max(evidence["samples_ns"][route]))
                    self.assertEqual({k: v for k, v in found.items() if k != "portfolio"},
                                     routes.choose(key, profile, objective))

    def test_inconclusive_or_tied_orders_keep_original_capacity_fallback(self):
        for durations in ((8, 5, 7, 4), (8, 5, 7, 7)):
            key, profile = sample(durations)
            result = self.replay(key, profile)
            self.assertEqual(result["route"], "pd0")
            self.assertEqual(result["portfolio"]["admitted"], ["pd0"])

    def test_mock_is_audited_but_never_enters_measured_portfolio(self):
        key, profile = sample(backend="mock")
        result = self.replay(key, profile)
        self.assertIsNone(result["portfolio"])
        self.assertEqual(result["route"], "pd0")
        profile["arms"][2]["closed"] = False
        with self.assertRaisesRegex(ValueError, "route or close"):
            self.replay(key, profile)

    def test_rejects_wrong_digest_stale_key_and_bad_receipts(self):
        key, profile = sample()
        with self.assertRaisesRegex(ValueError, "profile digest"):
            self.replay(key, profile, pin="0"*64)
        with self.assertRaisesRegex(ValueError, "stale platform"):
            self.replay(dict(key, program="stale"), profile)
        controls = (("pair", 0, "pair or run"), ("closed", False, "route or close"))
        for field, value, reason in controls:
            mutated = deepcopy(profile)
            mutated["arms"][2][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason):
                self.replay(key, mutated)
        for field, value, reason in (("max_normalized_error", 2, "numerics"),
                                     ("output", "c"*64, "non-repeatable results")):
            mutated = deepcopy(profile)
            mutated["arms"][0]["requests"][1][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, reason):
                self.replay(key, mutated)

    def test_portfolio_rechecks_both_physical_budgets(self):
        key, profile = sample()
        key["budget"]["rows"]["granted_bytes"][1] = key["arena"]+1
        profile["key"] = deepcopy(key)
        for i in (1, 2):
            arm = profile["arms"][i]
            for state in (arm["loaded"], arm["released"], *(r["after"] for r in arm["requests"])):
                state["pd"][1]["peak_bytes"] = key["arena"]+1
        with self.assertRaisesRegex(ValueError, "portfolio changed the agreed route"):
            self.replay(key, profile)

    def test_opt_in_retains_ordinary_callback_during_execution(self):
        original = object()
        calls = []

        def main(args, *, include_portfolio):
            self.assertTrue(include_portfolio)
            calls.append(args)
            self.assertIs(stub.replay, original)

        stub = SimpleNamespace(replay=original, main=main)
        with patch.dict(sys.modules, run_routes=stub):
            portfolio_routes.main(["execute", "lib", "model", "upstream", "out", "--offline",
                                   "--profile", str(self.profile), "--sha256", "a"*64])
        self.assertIs(stub.replay, original)
        args, = calls
        self.assertFalse(args.collect)
        self.assertTrue(args.offline)
        self.assertEqual(args.profile, self.profile)


if __name__ == "__main__":
    unittest.main()
