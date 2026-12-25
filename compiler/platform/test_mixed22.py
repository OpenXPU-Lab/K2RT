# SPDX-License-Identifier: Apache-2.0
"""Synthetic costs and test doubles exercise contracts only."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import Mock

from compiler.portfolio import Op, View, Limits, digest
from .execution_audit22 import Placement, ExecutionEvent, AuditRejected
from .mixed22 import (Projection, Partition, MixedGraph, Cost,
                      Interval, XDNN, HOST_F16)
from .w8_binding22 import W8Binding, FP16Host

PIN = digest("fixture")
DEV = View("f16.row", "pd0")
P = Projection(1, 128, 128, ((PIN, PIN),), digest("ordered-batch"), host_corr=True)
ATTN = Op("attention", (1, 128), "f16", digest("attention"))
CAPS = frozenset((XDNN, "pd1", "cpu.explicit", "native"))
LIMIT = Limits("stack-a", CAPS, frozenset(("validated-pipeline",)), (512, 512))
INPUT = FP16Host(1, 128, bytes(256))


def graph(limits=LIMIT, ops=(P.op, ATTN)):
    return MixedGraph(ops, tuple(digest(i) for i in range(len(ops)+1)), limits,
                      reserved=(32, 256), resident_key=PIN)


def runner(placement, *, correction=False):
    def run(value, audit, label):
        audit.observe(ExecutionEvent(label, placement, PIN, owner="owner"))
        if correction:
            audit.observe(ExecutionEvent(label + ".correction", Placement.CPU_EXPLICIT, PIN, owner="owner"))
        return value
    return run


def add(g, i, j, name, a, b, ns, *, setup=0, peak=(0, 0), observed=Placement.K200):
    cost = Cost(g.scope(i, j, name, a, b, PIN), PIN, (Interval(ns),), peak, setup)
    g.register(i, j, name, a, b, PIN, runner(observed), cost, owner="owner",
               capabilities=frozenset(("native",)))


def add_w8(g, peak=(0, 120)):
    adapter = Mock(spec=W8Binding, pd=1, owner="owner", n=P.n, k=P.k, gated=False, host_corr=True)
    adapter.attest = Mock()
    adapter.side_effect = runner(Placement.K200, correction=True)
    scope = g.scope(0, 1, XDNN+".pd1", HOST_F16, HOST_F16, PIN)
    cost = Cost(scope, PIN, (Interval(3, communication=2, sync=1),), peak, 5)
    g.register_w8(0, P, adapter, PIN, cost)


class MixedTests(TestCase):
    def test_joint_path(self):
        g = graph()
        add_w8(g)
        add(g, 0, 1, "mac", HOST_F16, DEV, 19)
        add(g, 1, 2, "attention", DEV, DEV, 5)
        # Device memory is independent. Even a fast producer cannot skip upload.
        solo = g.compile(HOST_F16, DEV)
        self.assertEqual(solo.plan.score_ns, 24)
        add(g, 1, 1, "materialize", HOST_F16, DEV, 3)
        candidate = g.compile(HOST_F16, DEV)
        self.assertEqual(candidate.plan.recipes, (XDNN+".pd1", "materialize", "attention"))
        self.assertEqual(candidate.plan.score_ns, 19)
        output, audits = candidate.execute(INPUT, admission=lambda *_: True)
        self.assertIs(output, INPUT)
        self.assertEqual([len(a.events) for a in audits], [2, 1, 1])
        with self.assertRaises(ValueError):
            candidate.execute(FP16Host(2, 128, bytes(512)), admission=lambda *_: True)
        with self.assertRaises(ValueError):
            candidate.execute(INPUT, admission=lambda key, offer, step: step.name != "attention")
        with self.assertRaises(ValueError):
            add(g, 0, 1, XDNN+".pd1", HOST_F16, HOST_F16, 1)

    def test_resident_scope(self):
        programs = []
        for identity in ("original", "changed"):
            g = MixedGraph((P.op,), (PIN, digest(1)), LIMIT, reserved=(32, 256),
                           resident_key=digest(identity))
            add_w8(g)
            programs.append(g.compile(HOST_F16, HOST_F16))
        a, b = programs
        self.assertNotEqual(a.workload, b.workload)
        with self.assertRaises(ValueError):
            b.execute(INPUT, admission=lambda key, *_: key == a.workload)

    def test_transfer_cost_setup_and_capacity(self):
        for limits, expected in ((LIMIT, "mac"), (replace(LIMIT, requests=10), XDNN+".pd1"),
                                 (replace(LIMIT, budget=(512, 375), requests=10), "mac"),
                                 (replace(LIMIT, capabilities=CAPS-{"cpu.explicit"}, requests=10), "mac")):
            g = graph(limits)
            add_w8(g)
            add(g, 0, 1, "mac", HOST_F16, DEV, 12)
            add(g, 1, 1, "upload", HOST_F16, DEV, 4)
            add(g, 1, 2, "attention", DEV, DEV, 3)
            self.assertEqual(g.compile(HOST_F16, DEV).plan.recipes[0], expected)

    def test_no_unintended_fallback(self):
        g = graph()
        add(g, 0, 2, "device", HOST_F16, DEV, 4, observed=Placement.CPU_EXPLICIT)
        with self.assertLogs(level="ERROR"), self.assertRaises(AuditRejected):
            g.compile(HOST_F16, DEV).execute(INPUT, admission=lambda *_: True)

    def test_scope_mismatch(self):
        for op in (replace(P, batch=digest("other")), replace(P, host_corr=False),
                   replace(P, weights=((PIN, digest("other-scale")),))):
            with self.assertRaises(ValueError):
                add_w8(graph(ops=(op.op, ATTN)))
        g = graph(ops=(P.op, P.op))
        add_w8(g)
        with self.assertRaises(ValueError):
            g.compile(HOST_F16, HOST_F16)
        with self.assertRaises(ValueError):
            add_w8(g, peak=(0,))
        with self.assertRaises(ValueError):
            Projection(0, 128, 128, P.weights, PIN)

    def test_partition_contract_only(self):
        Partition(128, ((1, 0, 64), (0, 64, 128)), PIN, PIN)
        with self.assertRaises(ValueError):
            Partition(128, ((0, 0, 64), (1, 63, 128)), PIN, PIN)
