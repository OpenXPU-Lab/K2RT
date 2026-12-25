# SPDX-License-Identifier: Apache-2.0
"""Portfolio graph tests with synthetic pricing and explicit owner doubles."""

from dataclasses import replace
from types import SimpleNamespace
from threading import get_ident
from unittest import TestCase
from unittest.mock import Mock, patch

from compiler.portfolio import Limits, Op, View, digest
from compiler.v04.commands import BUFFER, Kernel, Launch, Signature, View as NativeView, Wait
from runtime.native import Native, _ImageBinding

from .execution_audit22 import AuditRejected, ExecutionEvent, Placement
from .mixed22 import Cost, Interval
from .mixed35 import Graph, NativeRegion, Node, Storage, Tensor, _PREPARED
from .w8_binding22 import FP16Host, W8Binding
from .mixed22 import HOST_F16, Projection, XDNN

PIN = digest("fixture")
CAPS = frozenset(("cl", "pd0", "pd1", XDNN))
H = Storage(View("f32.row", "host"), None, None, 16)
D = Storage(View("f32.row", "pd1"), 2, "native", 16)
L = Storage(View("f32.row", "pd1.l3"), 3, "native", 16)


def t(name):
    return Tensor(name, (1, 4), "f32")


def op(name, inputs, output):
    return Node(name, Op(name, (1, 4), "f32", digest(name)), inputs, t(output))


def make(nodes, inputs, outputs, budget=(128, 128, 128, 128), requests=1, reserved=(0, 0, 16, 16)):
    limits = Limits("reviewed", CAPS, frozenset(("compatible",)), budget, requests)
    return Graph(nodes, inputs, outputs, limits, resident_key=PIN, reserved=reserved,
                 pd_pools=((0, 1), (2, 3)))


def layout(graph, index, **devices):
    return tuple((name, devices.get(name, H)) for name in graph.frontiers[index])


def cost(graph, start, end, name, source, target, ns, *, imp=PIN, setup=0, peak=(0, 0, 0, 0)):
    return Cost(graph.scope(start, end, name, source, target, imp), PIN, (Interval(ns),), peak, setup)


def register(g, start, end, name, source, target, ns, updates, *, owner="native",
             placement=Placement.K200, seen=None, setup=0, peak=(0, 0, 0, 0)):
    def run(values, audit, label):
        if seen is not None:
            seen.append((name, tuple(values)))
        audit.observe(ExecutionEvent(label, placement, PIN, owner=owner))
        return updates(values)

    g.register(start, end, name, source, target, PIN, run,
               cost(g, start, end, name, source, target, ns, setup=setup, peak=peak), owner=owner,
               capabilities=frozenset(("cl",)))


class MixedGraphTests(TestCase):
    def test_graph_global_cost_residual_and_explicit_move(self):
        nodes = (op("projection", ("x",), "q"), op("attention", ("q", "r"), "y"))
        g = make(nodes, (t("x"), t("r")), ("y",), requests=2)
        source, mid, mid_device, target = layout(g, 0), layout(g, 1), layout(g, 1, q=D), layout(g, 2)
        seen = []
        register(g, 0, 1, "host-projection", source, mid, 2, lambda x: {"q": x["x"]}, seen=seen)
        register(g, 0, 1, "device-projection", source, mid_device, 15, lambda x: {"q": x["x"]}, seen=seen)
        register(g, 1, 2, "attention", mid_device, target, 3, lambda x: {"y": x["q"] + x["r"]}, seen=seen)
        register(g, 0, 2, "whole", source, target, 10, lambda x: {"y": x["x"] + x["r"]}, seen=seen)
        self.assertEqual(g.compile(source, target).plan.recipes, ("whole",))
        register(g, 1, 1, "upload", mid, mid_device, 2, lambda x: dict(x), setup=1, seen=seen)
        program = g.compile(source, target)
        self.assertEqual(program.plan.recipes, ("host-projection", "upload", "attention"))
        self.assertEqual(program.plan.score_ns, 15)
        value, audits = program.execute({"x": b"a", "r": b"b"}, admission=lambda *_: True, validate=lambda *_: True)
        self.assertEqual(value, {"y": b"ab"})
        self.assertEqual(seen, [("host-projection", ("x",)), ("upload", ("q",)), ("attention", ("r", "q"))])
        self.assertTrue(all(audit.passed for audit in audits))
        seen.clear()
        with self.assertRaisesRegex(ValueError, "unadmitted"):
            program.execute({"x": b"a", "r": b"b"}, admission=lambda _, o, s: s.recipe != "attention",
                            validate=lambda *_: True)
        self.assertEqual(seen, [])

    def test_independent_pools_and_live_through_capacity(self):
        nodes = (op("left", ("x",), "q"), op("right", ("q", "r"), "y"))
        g = make(nodes, (t("x"), t("r")), ("y",), budget=(100, 100, 47, 32))
        a = layout(g, 0, r=D)
        b = layout(g, 1, q=D, r=D)
        c = layout(g, 1, q=L, r=D)
        d = layout(g, 2)
        register(g, 0, 1, "q-hbm", a, b, 1, lambda x: {"q": 1})
        register(g, 1, 2, "hbm-join", b, d, 1, lambda x: {"y": 0})
        register(g, 0, 1, "q-l3", a, c, 2, lambda x: {"q": 1})
        register(g, 1, 2, "l3-join", c, d, 2, lambda x: {"y": 0})
        selected = g.compile(a, d).plan
        self.assertEqual(selected.recipes, ("q-l3", "l3-join"))
        self.assertEqual(selected.offers[0].peak, (0, 0, 32, 32))

    def test_missing_executor_precision_scope_cpu_and_ownership_rejected(self):
        g = make((op("layer", ("x", "r"), "y"),), (t("x"), t("r")), ("y",))
        a, b = layout(g, 0, x=D), layout(g, 1)
        price = cost(g, 0, 1, "layer", a, b, 1)
        reject = (None, lambda: None)
        with self.assertRaisesRegex(ValueError, "unbound"):
            g.register(0, 1, "layer", a, b, PIN, reject[0], price, owner="native", capabilities=frozenset())
        with self.assertRaisesRegex(ValueError, "unbound"):
            g.register(0, 1, "layer", a, b, PIN, reject[1], replace(price, scope=digest("wrong")),
                       owner="native", capabilities=frozenset())
        with self.assertRaisesRegex(ValueError, "foreign"):
            register(g, 0, 1, "layer", a, b, 1, lambda _: {"y": 0}, owner="other")
        with self.assertRaisesRegex(ValueError, "unbound"):
            g.register(0, 1, "layer", a, b, PIN, reject[1], price, owner="native",
                       capabilities=frozenset(), placement=Placement.CPU_EXPLICIT)
        with self.assertRaisesRegex(ValueError, "no calibrated"):
            g.compile(a, b)
        register(g, 0, 1, "cpu-leak", a, b, 1, lambda _: {"y": 0}, placement=Placement.CPU_FALLBACK)
        with self.assertLogs(level="ERROR"), self.assertRaises(AuditRejected):
            g.compile(a, b).execute({"x": 0, "r": 0}, admission=lambda *_: True, validate=lambda *_: True)

    def test_dependency_shape_and_logical_frontier_reject(self):
        with self.assertRaisesRegex(ValueError, "unbound"):
            make((op("layer", ("future",), "y"),), (t("x"),), ("y",))
        with self.assertRaisesRegex(ValueError, "unobserved"):
            make((op("layer", ("x",), "unused"), op("other", ("x",), "y")), (t("x"),), ("y",))
        g = make((op("layer", ("x",), "q"), op("join", ("q", "r"), "y")), (t("x"), t("r")), ("y",))
        with self.assertRaisesRegex(ValueError, "live-through"):
            register(g, 0, 1, "invalid", layout(g, 0), layout(g, 1, r=D), 1, lambda _: {"q": 0})
        with self.assertRaisesRegex(ValueError, "frontier"):
            g.compile((("x", H),), layout(g, 2))
        with self.assertRaisesRegex(ValueError, "invalid layout"):
            g.compile(layout(g, 0, x=replace(H, nbytes=2)), layout(g, 2))

    def test_w8_owner_route_and_host_correction_gate(self):
        projection = Projection(1, 64, 64, ((PIN, PIN),), PIN)
        x, y = (Tensor(name, (1, 64), "f16") for name in ("x", "y"))
        g = make((Node("w8", projection.op, ("x",), y),), (x,), ("y",))
        host = Storage(HOST_F16, None, None, 128)
        source, target = (("x", host),), (("y", host),)
        w8 = Mock(spec=W8Binding, pd=1, owner="w8", n=64, k=64, gated=False, host_corr=False)
        w8._lease = object()
        w8._verified.return_value = SimpleNamespace(capacity=16)
        def invoke(value, audit, label):
            audit.observe(ExecutionEvent(label, Placement.K200, PIN, owner="w8"))
            return value

        w8.side_effect = invoke
        recipe = XDNN + ".pd1"
        price = cost(g, 0, 1, recipe, source, target, 1)
        g.register_w8(0, projection, w8, source, target, PIN, price)
        value = FP16Host(1, 64, bytes(128))
        output, _ = g.compile(source, target).execute({"x": value}, admission=lambda *_: True, validate=lambda *_: True)
        self.assertIs(output["y"], value)
        w8.attest.assert_called_with(PIN, projection.weights)
        second = Mock(spec=W8Binding, pd=1, owner="other-w8", n=64, k=64, gated=False, host_corr=False)
        second._lease = object()
        second._verified.return_value = SimpleNamespace(capacity=16)
        with self.assertRaisesRegex(ValueError, "live owner allocations"):
            g.register_w8(0, projection, second, source, target, PIN, price)
        w8._verified.return_value.capacity = 17
        with self.assertRaisesRegex(ValueError, "capacity changed"):
            g.compile(source, target).execute({"x": value}, admission=lambda *_: True, validate=lambda *_: True)
        w8.host_corr = True
        with self.assertRaisesRegex(ValueError, "CPU correction"):
            g.register_w8(0, projection, w8, source, target, PIN, price)

    def test_native_region_attests_prepared_session_and_fence(self):
        node = op("attn", ("x",), "y")
        g = make((node,), (t("x"),), ("y",), reserved=(0, 0, 32, 16))
        src = NativeView(1, 100, 0, 16)
        dst = NativeView(1, 101, 0, 16)
        kernel = Kernel(Signature("test", ("f32", "f32"), ("row", "row")), "test", (BUFFER, BUFFER),
                        4, 16, frozenset(("cl",)), lambda _: (16, 16))
        commands = (Launch(1, kernel, (src, dst)), Wait(1))
        native = Mock(spec=Native, replay=True, session=SimpleNamespace(value=11), owner_thread=get_ident())
        native.graphs = {commands: 12}
        native.extents = {(1, 100): 16, (1, 101): 16}
        native.kernels = {(1, "test"): _ImageBinding(13, "cl", PIN, 0, (4, 16, (BUFFER, BUFFER)))}
        native.location.side_effect = lambda v: (v.owner, v.allocation + 1, v.offset)
        before = dict(failed=0, closing=0, pending_mask=0, ambiguous_mask=0, status=0, sdk=0, pd_mask=2,
                      pinned_mask=2, launches=0, launch_attempts=0, waits=0, copy_bytes=0, h2d_bytes=0, d2h_bytes=0,
                      code_h2d_bytes=0, code_d2h_bytes=0, allocations=0, releases=0, bindings=0)
        after = dict(before, launches=1, launch_attempts=1, waits=1)
        native.report.side_effect = [before, after]
        types = {"x": ("f32", (1, 4), 16), "y": ("f32", (1, 4), 16)}
        with self.assertRaisesRegex(ValueError, "alias"):
            NativeRegion(native, "native", commands, {"x": src}, {"y": src}, source_pin=PIN,
                         operations=(node.op,), tensor_types=types, contract="test", _prepared=_PREPARED)
        binding = NativeRegion(native, "native", commands, {"x": src}, {"y": dst}, source_pin=PIN,
                               operations=(node.op,), tensor_types=types, contract="test", _prepared=_PREPARED)
        a, b = layout(g, 0, x=replace(D, resident=True)), layout(g, 1, y=replace(D, resident=True))
        price = cost(g, 0, 1, "native", a, b, 1, imp=binding.implementation)
        g.register_native(0, 1, "native", a, b, binding, price, capabilities=frozenset(("cl",)))
        p = g.compile(a, b)
        result, _ = p.execute({"x": src}, admission=lambda *_: True, validate=lambda *_: True)
        self.assertEqual(result, {"y": dst})
        native.execute.assert_called_once_with(commands)
        native.session.value += 1
        with self.assertRaisesRegex(ValueError, "identity drift"):
            p.execute({"x": src}, admission=lambda *_: True, validate=lambda *_: True)

    def test_measured_native_transfers_preserve_f32_and_fp16(self):
        for dtype, payload in (("f32", bytes(range(16))), ("f16", FP16Host(1, 4, bytes(range(8))))):
            tensors = tuple(Tensor(name, (1, 4), dtype) for name in ("x", "y"))
            node = Node("device", Op("device", (1, 4), dtype, PIN), ("x",), tensors[1])
            g = make((node,), tensors[:1], ("y",), reserved=(0, 0, 32, 16))
            host = Storage(View(f"{dtype}.row", "host"), None, None, tensors[0].nbytes)
            device = Storage(View(f"{dtype}.row", "pd1"), 2, "native", tensors[0].nbytes, resident=True)
            src, dst = (NativeView(1, n, 0, host.nbytes) for n in (1, 2))
            native = Mock(spec=Native, session=SimpleNamespace(value=11), owner_thread=get_ident())
            native.extents = {(1, 1): host.nbytes, (1, 2): host.nbytes}
            native.location.side_effect = lambda v: (v.owner, v.allocation, v.offset)
            native.download.return_value = raw = payload if dtype == "f32" else payload.data
            zero = dict(failed=0, closing=0, pending_mask=0, ambiguous_mask=0, status=0, sdk=0, pd_mask=2, pinned_mask=2,
                        launches=0, launch_attempts=0, waits=0, copy_bytes=0, h2d_bytes=0, d2h_bytes=0)
            up = dict(zero, h2d_bytes=host.nbytes)
            native.report.side_effect = [zero, up, up, dict(up, d2h_bytes=host.nbytes)]
            a, b, c, d = (("x", host),), (("x", device),), (("y", device),), (("y", host),)
            def transfer(i, name, source, target, mapping):
                g.register_native_host_transfer(i, name, source, target, native, mapping, PIN,
                                                cost(g, i, i, name, source, target, 1),
                                                owner="native", capabilities=frozenset())

            transfer(0, "upload", a, b, {"x": src})
            register(g, 0, 1, "device", b, c, 1, lambda values: {"y": dst} if values == {"x": src} else {})
            transfer(1, "download", c, d, {"y": dst})
            output, _ = g.compile(a, d).execute({"x": payload}, admission=lambda *_: True, validate=lambda *_: True)
            self.assertEqual(output, {"y": payload})
            native.upload.assert_called_once_with(src, raw)
            native.download.assert_called_once_with(dst)
            wrong = (("x", replace(device, view=View("packed", "pd1"))),)
            with self.assertRaisesRegex(ValueError, "layout"):
                transfer(0, "bad", a, wrong, {"x": src})

    def test_existing_m28_and_m1_lowerers_bind_exact_projection(self):
        from compiler.v04 import group20, stream16
        from tensor.kl1_hpc_dense import scaleadd
        from tensor.kl1_hpc_m1_grouped.contract import IMAGE_PIN
        from .test_projection20 import FrameworkProjectionTest

        framework = FrameworkProjectionTest()
        framework.setUp()
        graph = framework.lower_with()
        images = {kernel.symbol: (engine, sha) for kernel, engine, sha in scaleadd.STAGES.values()}
        images[group20.PRODUCT.symbol] = ("sdnn", IMAGE_PIN)
        images[stream16.PACK.symbol] = ("cl", stream16.IMAGE_PINS["pack"])
        for index, family in enumerate(("m28", "m1")):
            commands = graph.plan.steps[index].commands
            launches = [c for c in commands if isinstance(c, Launch)]
            src = launches[0].arguments[0]
            dst = launches[-1].arguments[2 if family == "m28" else 4]
            native = Mock(spec=Native, replay=True, session=SimpleNamespace(value=11), owner_thread=get_ident())
            native.extents = graph.plan.capacities
            native.graphs = {commands: 5}
            native.location.side_effect = lambda v: (v.owner, v.allocation, v.offset)
            native.kernels = {(cmd.owner, k.symbol): _ImageBinding(i, *images[k.symbol], 0,
                              (k.cluster_count, k.core_count, k.kinds))
                              for i, cmd in enumerate(launches, 1) for k in (cmd.kernel,)}
            verify = Mock(return_value=True)
            identity = dict(provider_pin=PIN, weights_sha256=PIN, resident_weights_sha256=(PIN, PIN),
                            verify_weights=verify)
            with patch("compiler.platform.mixed35._provider_pin", return_value=PIN):
                binding = NativeRegion.from_projection(native, "native", graph, index, family, {"x": src},
                                                       {"y": dst}, **identity)
                with self.assertRaisesRegex(ValueError, "activation or output"):
                    NativeRegion.from_projection(native, "native", graph, index, family, {"x": dst},
                                                 {"y": src}, **identity)
            operation, = binding.operations
            self.assertEqual(operation.shape, (28 if index == 0 else 1, 2048, 2048))
            binding.attest()
            verify.assert_called_once_with(native, "native", 11, PIN, binding.weight_binding[0][1])
            verify.return_value = False
            with self.assertRaisesRegex(ValueError, "resident weight generation"):
                binding.attest()

    def test_existing_attention_portfolio_binds_request_images_and_operation(self):
        from compiler.v04 import attention20
        from compiler.v04.attention20_test import EVIDENCE, layout as attn_layout, limits
        from compiler.v04.attention20 import NATIVE_PINS

        geometry, (_, prefix, _) = next(iter(attention20.D128.items()))
        request = attention20.Request(attention20.ORDERED128, geometry, prefix)
        views, capacities = attn_layout(0, request)
        plan = attention20.Portfolio(EVIDENCE).select(0, request, views, capacities, limits(request))
        commands, = plan.invoke()
        arm = plan.recipes[0].rsplit(".", 1)[1]
        prepared = attention20.Prepared(request, arm, commands)
        native = Mock(spec=Native, replay=True, session=SimpleNamespace(value=11), owner_thread=get_ident())
        native.extents = capacities
        native.graphs = {commands: 5}
        native.location.side_effect = lambda v: (v.owner, v.allocation, v.offset)
        native.kernels = {(0, symbol): _ImageBinding(i, "cl", sha, 0, (4, 16, cmd.kernel.kinds))
                          for i, (cmd, (_, symbol, sha)) in
                          enumerate(zip(commands[:-1], attention20.images_for(request, arm), strict=True), 1)}
        inputs = ("q", "k", "v", "prefix")
        verify = Mock(return_value=True)
        with patch("compiler.platform.mixed35._provider_pin", return_value=next(iter(NATIVE_PINS))):
            binding = NativeRegion.from_attention(native, "native", prepared, plan, inputs, "y", verify_prefix=verify)
            key = (0, commands[0].kernel.symbol)
            native.kernels[key] = native.kernels[key]._replace(digest=PIN)
            with self.assertRaisesRegex(ValueError, "image differs"):
                NativeRegion.from_attention(native, "native", prepared, plan, inputs, "y", verify_prefix=verify)
            native.kernels[key] = binding.images[0][2]
        binding.attest()
        verify.assert_called_once_with(native, "native", 11, views[3], request.visible)
        verify.return_value = False
        with self.assertRaisesRegex(ValueError, "visible prefix"):
            binding.attest()

        op, = binding.operations
        tensors = tuple(Tensor(name, (view.size // 4,), dtype)
                        for name, view, dtype in zip(inputs, views[:4], ("f32", "f32", "f32", "u32"), strict=True))
        out = Tensor("y", (views[-1].size // 4,), "f32")
        def rep(tensor):
            return tensor.name, Storage(View(f"{tensor.dtype}.pages", "pd0"), 0, "native", tensor.nbytes, resident=True)

        source, target = tuple(map(rep, tensors)), (rep(out),)
        g = Graph((Node("paged", op, inputs, out),), tensors, ("y",),
                  limits(request), reserved=(sum(capacities.values()), 0), resident_key=PIN)
        g.register_attention(0, source, target, binding, plan, additional_peak=(0, 0))
        self.assertEqual(g.compile(source, target).plan.score_ns, plan.score_ns)
        changed = replace(op, semantic_sha256=PIN)
        wrong = Graph((Node("paged", changed, inputs, out),), tensors, ("y",),
                      limits(request), reserved=(sum(capacities.values()), 0), resident_key=PIN)
        with self.assertRaisesRegex(ValueError, "workload"):
            wrong.register_attention(0, source, target, binding, plan, additional_peak=(views[4].size, 0))
        missing_scratch = Graph((Node("paged", op, inputs, out),), tensors, ("y",), limits(request),
                                reserved=(sum(capacities.values()) - views[4].size, 0), resident_key=PIN)
        with self.assertRaisesRegex(ValueError, "published peak"):
            missing_scratch.register_attention(0, source, target, binding, plan, additional_peak=(0, 0))
