# SPDX-License-Identifier: Apache-2.0
"""Measured KL1 projection regions. No conversions, host fallbacks or implicit repartitioning."""
import json
from pathlib import Path

from compiler.portfolio import Limits, Offer, Op, Registry, View, check, digest
from tensor.kl1_hpc_dense import scaleadd
from . import group20, multi17_three, stream16

PIN = "290ac0fff0e7b1feea99e6319c240e23c344501faeeaeb5ea5c2112bb2f38105"
MODES = ("control", "m28", "m1", "both", "auto")


def load_prices():
    prices = json.loads(Path(__file__).with_name("prices20.json").read_bytes())
    check(digest(prices) == PIN, "changed projection calibration")
    return {(p["pd"], p["rows"], p["n"], p["k"], p["head"]): p for p in prices["regions"]}


class Policy:
    """Choose per region on the assigned domain. Check total live arenas before binding.

    M28 includes pack, product and finish. T2 is an estimate from seven
    measured four-row windows. For M1 the encoding is already shared, so
    both arms start after the same pack. These costs are not a prediction
    of end-to-end latency or of the other domain's queueing delays.
    """
    def __init__(self, mode, budget):
        check(mode in MODES and len(budget) == 2 and all(type(x) is int and x > 0 for x in budget),
              "KL1 projection limits")
        self.mode = mode
        self.budget = tuple(budget)
        self.prices = load_prices()
        self._decisions = {}
        self._allocated = None

    def _choose(self, pd, rows, n, k, head):
        key = pd, rows, n, k, head
        check(type(pd) is int and pd in (0, 1) and type(head) is bool and
              all(type(x) is int and x > 0 for x in (n, k)), "projection dimensions")
        if key in self._decisions:
            return self._decisions[key][0]
        p = self.prices[key]
        if rows == 28:
            contract = "stream16.three"
            a, b = "three.t2", "scaleadd.m28"
            common = n*k*17//16 + 4*rows*(k+n)
            _, codes, meta = multi17_three.pack_spans((2, k//32))
            _, packed, info, _, _, partial, _ = scaleadd.spans((rows, n, k//32, n))
            needs = common+codes+meta, common+packed+info+partial
            alternatives = ("m28", "both", "auto")
        else:
            contract = "stream16.ordered.product"
            a, b = "stream16", "grouped.tail" if head else "grouped"
            payload = sum(stream16.product_spans((n, k//32, 16, 0)))
            needs = payload, payload
            alternatives = ("m1", "both", "auto")
        registry = Registry()
        op = Op("project", (rows, n, k), "W8", digest([contract, head, n, k]))
        view = View("w8.planes.k32", f"pd{pd}")
        hw = "kl1." + PIN
        limits = Limits(hw, frozenset(["cl", "sdnn"]), frozenset([contract]), self.budget)
        for selected, name, need, samples in zip((False, True), (a, b), needs,
                                                 (p["base"], p["new"]), strict=True):
            if selected and self.mode not in alternatives:
                continue
            if not selected and self.mode in alternatives and self.mode != "auto":
                continue
            offer = Offer(name, (op,), view, view, hw, limits.capabilities, contract,
                          tuple(need if i == pd else 0 for i in range(len(self.budget))),
                          tuple(samples), digest([p, name, PIN]))
            registry.register(offer, lambda use=selected: use)
        plan = registry.choose((op,), view, view, limits)
        use, = plan.invoke()
        record = dict(pd=pd, rows=rows, n=n, k=k, head=head, contract=contract,
                      live_region_bytes=list(needs), **plan.record())
        self._decisions[key] = use, record
        return use

    def choose_m28(self, pd, remaining, n, k, pitch):
        check(type(remaining) is int and remaining > 0 and type(pitch) is int, "row count or pitch")
        if remaining < 28 or (28, n, k//32, pitch) not in scaleadd.SHAPES or k % 32:
            return False
        return self._choose(pd, 28, n, k, False)

    def choose_m1(self, pd, n, k, *, output_head=False):
        if not group20.supports(n, k, output_head=output_head):
            return False
        return self._choose(pd, 1, n, k, output_head)

    def fit(self, allocations):
        check(len(allocations) == len(self.budget) and
              all(type(x) is int and 0 <= x <= cap for x, cap in zip(allocations, self.budget)),
              "whole graph exceeds projection budget")
        self._allocated = tuple(allocations)
        return True

    def report(self):
        return dict(mode=self.mode, budget=list(self.budget), allocated=self._allocated,
                    profile_sha256=PIN, regions=[row for _, (_, row) in sorted(self._decisions.items())])
