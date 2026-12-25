# SPDX-License-Identifier: Apache-2.0
"""Offline tests. All timing inputs are synthetic prices, never hardware evidence."""
from dataclasses import replace
from hashlib import sha256
from struct import pack as word
import unittest
from unittest.mock import Mock, patch
from types import SimpleNamespace

from compiler.platform.mixed22 import Cost, HOST_F16, Interval, Projection, XDNN
from compiler.platform.execution_audit22 import ExecutionEvent, Placement
from compiler.platform.w8_binding22 import FP16Host, W8Binding
from compiler.platform.mixed35 import Storage
from compiler.platform.mixed35 import Node, Tensor
from compiler.portfolio import Limits, digest
from examples.reuse13.q414_adapter import pack_n32
from runtime import q4_mlp35 as native
from runtime import test_q4_mlp35 as fixtures
from .capacity import Budget, Pool, Span, paged_kv
from .formats import Weight
from .mlp35 import H, I, HOST, W13, CONTRACT, MLP, Provider, pack, resident_graph, sample_request, select


class PanelTests(unittest.TestCase):
    def test_scale_and_nibble_order(self):
        raw = b"".join(word("<H", x) + bytes((j + 17*i) & 255 for j in range(16))
                       for i, x in enumerate((0, 0x8000, 1, 0x83ff, 0x0400, 0x7bff, 0x14ab, 0xbaef)*64))
        w = Weight("q", "Q4_0", 128, 128, sha256(raw).hexdigest(), offset=8)
        self.assertEqual(b"".join(pack(w, bytes(8)+raw)), pack_n32(raw, 128, 128))
        for bad in (raw[1:], bytes(len(raw)), b"\x00\x7c" + raw[2:]):
            with self.assertRaises(ValueError):
                pack(w, bytes(8)+bad)
        with self.assertRaises(ValueError):
            MLP((w, w, w))

    def test_missing_q4_contract(self):
        weights = tuple(Weight(str(i), "Q4_0", n, k, "f"*64)
                        for i, (n, k) in enumerate(((I,H), (I,H), (H,I))))
        with self.assertRaises(ValueError):
            MLP(weights, replace(W13, scale_subnormals="flush-signed-zero"))
        with self.assertRaises(ValueError):
            MLP((replace(weights[0], format="IQ3_S"), *weights[1:]))
        with self.assertRaises(ValueError):
            MLP(weights, allowed_contracts=frozenset(("other",)))


class Integration(unittest.TestCase):
    def test_scoped_portfolio_and_native_boundary(self):
        # Freeze real dimensions, all six packed buffers and 13 real command descriptors.
        # Only the shared library / loader payloads are substituted in this test.
        fixtures.Q4MLPTest.setUpClass()
        f = fixtures.Q4MLPTest()
        f.setUp()
        self.addCleanup(f.doCleanups)
        raw = b"\0\0" + bytes([0x88])*16
        raw *= H*I//32
        weights = tuple(Weight(role, "Q4_0", n, k, sha256(raw).hexdigest())
                        for role, n, k in (("g",I,H), ("u",I,H), ("d",H,I)))
        op = MLP(weights, allowed_contracts=frozenset((CONTRACT, CONTRACT+".community-h")))
        def prepare(pd, encoder="community"):
            from types import MappingProxyType
            layout = f.program
            if encoder == "act37":
                actual = native.program(pd, gate_encoder=encoder)
                layout = replace(actual, images=MappingProxyType({k: f.program.images[k] for k in actual.images}))
            selected = {k: f.images[k] for k in layout.images}
            with patch.object(native, "program", return_value=layout):
                return op.prepare(dict.fromkeys("gud", raw), f.path, f.digest,
                                  dict(pd=pd, ordinal=pd, generation=8, pci=7, model=200), selected,
                                  gate_encoder=encoder, owner_path=f.owner_path,
                                  owner_sha256=f.owner_digest, xre_path=f.xre_path, xre_sha256=f.xre_digest)
        provider = prepare(1)
        session = provider.session
        self.assertEqual(dict(session.weights_sha256),
                         {k: sha256(blob).hexdigest() for k, blob in f.weights.items()})
        with self.assertRaises(ValueError):
            Provider(op, session, provider.panel_identity, None)
        self.assertEqual(session.contract, CONTRACT+".community-h")
        source, target = (("x", HOST),), (("y", HOST),)
        kv = paged_kv("kv", 1, tokens=9, page_tokens=8, k_token_bytes=64, v_token_bytes=64,
                      metadata_page_bytes=32, alignment=64, begin=0, end=1)
        budget = Budget((Pool(0, 0, 0), Pool(1, session.resident_bytes + 2176, 64)),
                        (*kv, Span("cache", 1, "l3", 64, 0, 1)))
        limits = Limits("test-only", provider.requires, frozenset((digest(op.op),)), budget.limits)
        def build(limits, budget):
            return resident_graph((Node("mlp", op.op, ("x",), Tensor("y",(1,H),"f32")),),
                                  (Tensor("x",(1,H),"f32"),), ("y",), limits, budget, (provider,),
                                  resident_key=digest("test"))
        graph = build(limits, budget)
        self.assertEqual(graph.reserved, limits.budget)
        small = replace(budget, pools=(budget.pools[0], replace(budget.pools[1], l3=63)))
        with self.assertRaises(ValueError):
            build(replace(limits, budget=small.limits), small)
        with self.assertRaises(ValueError):
            graph.compile(source, target)
        scope = provider.scope(graph, 0, source, target)
        cost = Cost(scope, digest("test-only"), (Interval(100, communication=9, sync=4),), (0,)*4)
        with self.assertRaises(ValueError):
            provider.register(graph, 0, source, target, replace(cost, scope=digest("GU34")))
        provider.register(graph, 0, source, target, cost)
        compiled = graph.compile(source, target)
        self.assertEqual(compiled.plan.score_ns, 113)
        x = word("<f", 1.0)*H
        def run(allow):
            return compiled.execute({"x": x}, admission=lambda *args: allow,
                                    validate=lambda t, layout, val: len(val) == t.nbytes)
        with self.assertRaises(ValueError):
            run(True)
        with self.assertRaisesRegex(ValueError, "no calibrated"):
            select(op, (provider,), limits, budget, resident_key=digest("test"), lookup=lambda _: None)
        compiled = select(op, (provider,), limits, budget, resident_key=digest("test"),
                          lookup={scope: cost}.get)
        self.assertIs(compiled.steps[0].binding, session)
        alt = prepare(1, "act37")
        self.assertNotEqual(provider.implementation, alt.implementation)
        def tariff(key):
            return replace(cost, scope=key, trials=(Interval(113 if key == scope else 100),),
                           setup_ns=0 if key == scope else 24)
        for requests, expected in ((1, session), (4, alt.session)):
            program = select(op, (alt, provider), replace(limits, requests=requests), budget,
                             resident_key=digest("test"), lookup=tariff)
            self.assertIs(program.steps[0].binding, expected)
        with self.assertRaisesRegex(ValueError, "invalid mixed graph"):
            resident_graph((Node("mlp", op.op, ("x",), Tensor("y",(1,H),"f32")),),
                           (Tensor("x",(1,H),"f32"),), ("y",), limits, budget, (provider,alt),
                           resident_key=digest("test"))
        self.assertEqual(f.provider.opened, 0)
        with session:
            with self.assertRaises(ValueError):
                run(False)
            self.assertEqual(f.provider.counters["launches"], 0)
            with self.assertRaises(ValueError):
                run(True)
            self.assertEqual(session.verify_storage()["guards_checked"], 48)
            result, reports = run(True)
            self.assertEqual(result["y"], x)
            self.assertTrue(reports[0].passed)
            self.assertEqual(f.provider.counters["launches"], 13)
            self.assertGreater(sample_request(session, x, expected_sha256=sha256(x).hexdigest()).elapsed, 0)
            self.assertEqual(f.provider.counters["launches"], 26)
            self.verify_mixed(provider, budget, limits, x)
            self.assertEqual(f.provider.counters["launches"], 39)
            with self.assertRaisesRegex(ValueError, "reference mismatch"):
                sample_request(session, x, expected_sha256="0"*64)
            self.assertFalse(session.live)
        with self.assertRaises(ValueError):
            run(True)

    def verify_mixed(self, provider, budget, limits, x):
        # An FP16 projection and an independent FP32 gated branch share a
        # single program, with no implicit cast and no speculatively run arm.
        pin = digest("fixture")
        projection = Projection(1, 64, 64, ((pin, pin),), pin)
        fp = FP16Host(1, 64, bytes(128))
        w8 = Mock(spec=W8Binding, pd=0, owner="w8", n=64, k=64, gated=False, host_corr=False)
        w8._lease = object()
        w8._verified.return_value = SimpleNamespace(capacity=512)

        def w8_call(value, audit, label):
            audit.observe(ExecutionEvent(label, Placement.K200, pin, owner="w8"))
            return value

        w8.side_effect = w8_call
        f16 = Storage(HOST_F16, None, None, 128)
        a, b = (Tensor(name, (1,64), "f16") for name in ("a", "b"))
        nodes = (Node("w8", projection.op, ("a",), b),
                 Node("mlp", provider.mlp.op, ("x",), Tensor("y",(1,H),"f32")))
        budget = Budget((Pool(0,512,0), budget.pools[1]),
                        (*budget.state, Span("w8",0,"hbm",512,0,2)))
        limits = replace(limits, budget=budget.limits, contracts=frozenset((digest(nodes),)),
                         capabilities=limits.capabilities | {XDNN,"pd0"})
        graph = resident_graph(nodes, (a, Tensor("x",(1,H),"f32")), ("b","y"), limits,
                               budget, (provider,), resident_key=pin)
        source = (("a", f16), ("x", HOST))
        middle = (("x", HOST), ("b", f16))
        target = (("b", f16), ("y", HOST))
        first = graph.scope(0, 1, XDNN+".pd0", source, middle, pin)
        graph.register_w8(0, projection, w8, source, middle, pin,
                          Cost(first, pin, (Interval(1),), (0,)*4))
        second = provider.scope(graph, 1, middle, target)
        provider.register(graph, 1, middle, target, Cost(second, pin, (Interval(2),), (0,)*4))
        plan = graph.compile(source, target)
        self.assertEqual(plan.plan.recipes, (XDNN+".pd0", provider.recipe))
        def run(allow):
            return plan.execute({"x": x, "a": fp}, admission=lambda key, offer, step: allow or step.start == 0,
                                validate=lambda t, layout, v: v is fp if t.dtype=="f16" else len(v)==t.nbytes)
        with self.assertRaises(ValueError):
            run(False)
        w8.assert_not_called()
        out, reports = run(True)
        self.assertEqual(out, {"b":fp, "y":x})
        self.assertEqual([r.events[0].owner for r in reports], ["w8",provider.session.owner_label])
