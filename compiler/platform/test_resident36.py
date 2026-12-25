# SPDX-License-Identifier: Apache-2.0
"""Host execution tests for expensed routes and typed, versioned device boundaries."""

from dataclasses import replace
from threading import get_ident
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

from compiler.portfolio import Limits, Op, View, digest
from compiler.v04.commands import BUFFER, Kernel, Launch, Signature, View as NativeView, Wait
from runtime.endpoints36 import Access, Allocation, EndpointLease, Space
from runtime.native import Native, _ImageBinding
from .mixed22 import Cost, Interval
from .mixed35 import EndpointStorage, Graph, NativeRegion, Node, Storage, Tensor, _PREPARED
from .resident36 import EndpointSlot, Movement, TransferCompletion


PROOF = digest("measured synthetic route")
HOST = Storage(View("f32.row", "host"), None, None, 16)
CAPS = frozenset(("cl", "transfer"))


class ResidentGraphTests(TestCase):
    def setUp(self):
        self.lease = EndpointLease()
        self.buffers = {}
        self.calls = []

    def allocate(self, pd, handle, *, owner="provider", session=19, space=Space.HBM, capacity=16, readback=None):
        allocation = Allocation(space, pd, 2 * pd + (space is Space.L3), owner, session, 1, handle, capacity)
        self.buffers[allocation] = bytearray(capacity)
        self.lease.register(allocation, attest=lambda candidate: candidate in self.buffers,
                            release=lambda candidate: self.buffers.pop(candidate) is not None,
                            readback=readback)
        return EndpointSlot(allocation, 0, 16, "f32", (1, 4), "f32.row")

    def read(self, endpoint):
        return bytes(self.buffers[endpoint.allocation][endpoint.offset:endpoint.stop])

    def write(self, endpoint, data):
        self.buffers[endpoint.allocation][endpoint.offset:endpoint.stop] = data

    def import_(self, slot):
        return self.lease.endpoint(slot.allocation, offset=slot.offset, extent=slot.extent,
                                   dtype=slot.dtype, shape=slot.shape, layout=slot.layout,
                                   access=Access.READ, initialized=True)

    @staticmethod
    def storage(slot, name):
        a = slot.allocation
        return EndpointStorage(View(slot.layout, f"pd{a.pd}.{a.space.value}"), a.pool, a.owner, slot.extent, True, name)

    def graph(self, *, residual=False, reserved=(32, 16, 48, 16)):
        x, r, q, y = (Tensor(name, (1, 4), "f32") for name in ("x", "r", "q", "y"))
        nodes = tuple(Node(name, Op(name, (1, 4), "f32", digest(name)), dependencies, tensor)
                      for name, dependencies, tensor in (("a", ("x",), q),
                                                        ("b", ("q", "r") if residual else ("q",), y)))
        limits = Limits("device-test", CAPS, frozenset(("contract",)), (64, 32, 64, 32))
        return Graph(nodes, (x, r) if residual else (x,), ("y",), limits, resident_key=PROOF,
                     reserved=reserved, pd_pools=((0, 1), (2, 3)), endpoint_lease=self.lease)

    @staticmethod
    def price(g, start, end, recipe, source, target, *, movement=False, slots=None):
        trial = Interval(0, communication=2, sync=1) if movement else Interval(3)
        scope = (g.scope(start, end, recipe, source, target, PROOF) if slots is None else
                 g.endpoint_scope(start, end, recipe, source, target, PROOF, slots=slots))
        return Cost(scope, PROOF, (trial,), (0, 0, 0, 0))

    def transfer(self, graph, index, source, target, name, movement, src, dst, *, run=None, fence=None, price=None):
        recipe = movement.value

        def transfer(use, host):
            self.assertEqual(use.protect, ())
            self.calls.append(recipe)
            raw = host if movement is Movement.H2D else self.read(use.reads[0])
            if movement is Movement.D2H:
                return TransferCompletion(movement, PROOF, d2h_bytes=16, host_bytes=raw)
            self.write(use.writes[0], raw)
            h2d = movement is Movement.H2D
            return TransferCompletion(movement, PROOF, h2d_bytes=16 * h2d, d2d_bytes=16 * (not h2d))

        slots = ({name: src} if src else {}, {name: dst} if dst else {})
        graph.register_endpoint_transfer(index, recipe, source, target, PROOF, run or transfer,
                                         price or self.price(graph, index, index, recipe, source, target,
                                                             movement=True, slots=slots),
                                         owner="transfer-service", capabilities=frozenset(("transfer",)),
                                         slots=slots,
                                         preflight=lambda: True, fence=fence or (lambda _: True), movement=movement)

    def region(self, graph, index, source, target, inputs, outputs, *, run=None, fence=None):
        recipe = f"region-{index}"

        def region(use):
            read, = use.reads.values()
            write, = use.writes.values()
            self.calls.append((recipe, read, write))
            data = self.read(read)
            self.write(write, bytes((x + 1) % 256 for x in data))
            return PROOF

        slots = (inputs, outputs)
        graph.register_endpoint_region(index, index + 1, recipe, source, target, PROOF, run or region,
                                       self.price(graph, index, index + 1, recipe, source, target, slots=slots),
                                       owner="provider", capabilities=frozenset(("cl",)), slots=slots,
                                       preflight=lambda: True, fence=fence or (lambda _: True))

    def invoke(self, program, values):
        return program.execute(values, admission=lambda *_: True, validate=lambda *_: True)

    def test_all_transfers_and_adjacent_providers_share_current_endpoint(self):
        graph = self.graph()
        x0, x1, x2, q, y = (self.allocate(pd, i) for i, pd in enumerate((0, 0, 1, 1, 1)))
        h = (("x", HOST),)
        a, b, c, mid, out = tuple(((name, self.storage(slot, tag)),) for name, slot, tag in
                                 (("x", x0, "in"), ("x", x1, "local-copy"), ("x", x2, "remote-copy"),
                                  ("q", q, "middle"), ("y", y, "output")))
        end = (("y", HOST),)
        self.transfer(graph, 0, h, a, "x", Movement.H2D, None, x0)
        self.transfer(graph, 0, a, b, "x", Movement.D2D_LOCAL, x0, x1)
        self.transfer(graph, 0, b, c, "x", Movement.D2D_CROSS_PD, x1, x2)
        self.region(graph, 0, c, mid, {"x": x2}, {"q": q})
        self.region(graph, 1, mid, out, {"q": q}, {"y": y})
        self.transfer(graph, 2, out, end, "y", Movement.D2H, y, None)
        program = graph.compile(h, end)
        self.assertEqual(program.plan.score_ns, 18)
        result, audit = self.invoke(program, {"x": b"a" * 16})
        self.assertEqual(result, {"y": b"c" * 16})
        self.assertEqual(program.plan.recipes, ("h2d", "d2d-local", "d2d-cross-pd", "region-0", "region-1", "d2h"))
        self.assertEqual(self.calls[3][2], self.calls[4][1])
        self.assertTrue(all(record.passed for record in audit))
        stale = self.calls[4][1]
        self.calls.clear()
        self.assertEqual(self.invoke(program, {"x": b"x" * 16})[0], {"y": b"z" * 16})
        with self.assertRaisesRegex(ValueError, "stale"):
            self.lease.validate(stale)

    def test_route_alias_ownership_budget_and_generic_bypass_are_rejected(self):
        graph = self.graph()
        src = self.allocate(0, 1)
        peer = self.allocate(1, 2, session=20)
        a = (("x", self.storage(src, "source")),)
        bad = (("x", self.storage(src, "alias")),)
        b = (("q", self.storage(peer, "foreign-session")),)
        with self.assertRaisesRegex(ValueError, "alias"):
            self.transfer(graph, 0, a, bad, "x", Movement.D2D_LOCAL, src, src)
        with self.assertRaisesRegex(ValueError, "foreign"):
            self.region(graph, 0, a, b, {"x": src}, {"q": peer})
        with self.assertRaisesRegex(ValueError, "typed device route"):
            graph.register(0, 1, "raw", a, b, PROOF, lambda *_: None,
                           self.price(graph, 0, 1, "raw", a, b), owner="provider", capabilities=CAPS)
        with self.assertRaisesRegex(ValueError, "route"):
            self.transfer(graph, 0, a, (("x", b[0][1]),), "x", Movement.D2D_LOCAL, src, peer)
        with self.assertRaisesRegex(ValueError, "communication cost"):
            self.transfer(graph, 0, (("x", HOST),), a, "x", Movement.H2D, None, src,
                          price=self.price(graph, 0, 0, "h2d", (("x", HOST),), a))
        self.allocate(0, 3, capacity=32)
        with self.assertRaisesRegex(ValueError, "exceed graph reservation"):
            graph.bind_endpoint("x", a[0][1], src)

    def test_cross_pd_receipt_rejects_hidden_host_staging(self):
        graph = self.graph()
        src, dst, q, y = (self.allocate(pd, i) for i, pd in enumerate((0, 1, 1, 1)))
        a, b, mid, end = tuple(((name, self.storage(slot, name)),) for name, slot in
                               (("x", src), ("x", dst), ("q", q), ("y", y)))
        self.transfer(graph, 0, a, b, "x", Movement.D2D_CROSS_PD, src, dst,
                      run=lambda *_: TransferCompletion(Movement.D2D_CROSS_PD, PROOF,
                                                         h2d_bytes=16, d2d_bytes=16, d2h_bytes=16))
        self.region(graph, 0, b, mid, {"x": dst}, {"q": q})
        self.region(graph, 1, mid, end, {"q": q}, {"y": y})
        program = graph.compile(a, end)
        input_ = self.import_(src)
        with self.assertLogs(level="ERROR"), self.assertRaisesRegex(ValueError, "completion counters"):
            self.invoke(program, {"x": input_})
        self.assertTrue(self.lease.held)
        self.assertEqual(self.calls, [])
        with self.assertRaises(RuntimeError):
            self.lease.release(dst.allocation)
        self.lease.recover(lambda _: True)
        self.lease.release(dst.allocation)
        with self.assertRaisesRegex(ValueError, "stale"):
            self.invoke(program, {"x": input_})

    def test_live_residual_is_hidden_and_protected_even_on_foreign_owner(self):
        graph = self.graph(residual=True)
        src, q = (self.allocate(0, i) for i in range(2))
        r = self.allocate(1, 2, owner="other", session=20)
        y = self.allocate(1, 3, owner="other", session=20)
        x_store, q_store, r_store, y_store = (self.storage(slot, name)
                                              for slot, name in ((src, "x"), (q, "q"), (r, "r"), (y, "y")))
        a, mid, out = (("x", x_store), ("r", r_store)), (("r", r_store), ("q", q_store)), (("y", y_store),)
        residual = self.import_(r)

        def first(use):
            self.assertEqual(tuple(use.reads), ("x",))
            self.assertEqual(use.reads["x"].allocation.owner, "provider")
            self.write(use.writes["q"], b"q" * 16)
            return PROOF

        self.region(graph, 0, a, mid, {"x": src}, {"q": q}, run=first)
        with self.assertRaisesRegex(ValueError, "foreign"):
            self.region(graph, 1, mid, out, {"q": q, "r": r}, {"y": y})
        graph.bind_endpoint("r", r_store, r)
        # Exercise the first region with the matched live residual using a legal second provider after transfer.
        copied = self.allocate(1, 4, owner="other", session=20)
        moved = (("r", r_store), ("q", self.storage(copied, "copy")))
        self.transfer(graph, 1, mid, moved, "q", Movement.D2D_CROSS_PD, q, copied)

        def second(use):
            self.assertEqual(use.reads["q"].allocation.owner, "other")
            self.assertEqual(self.read(use.reads["q"]), b"q" * 16)
            self.assertEqual(use.reads["r"], residual)
            self.write(use.writes["y"], self.read(use.reads["q"]))
            return PROOF

        slots = ({"r": r, "q": copied}, {"y": y})
        graph.register_endpoint_region(1, 2, "second-owner", moved, out, PROOF, second,
                                       self.price(graph, 1, 2, "second-owner", moved, out, slots=slots), owner="other",
                                       capabilities=CAPS, slots=slots,
                                       preflight=lambda: True, fence=lambda _: True)
        result, _ = self.invoke(graph.compile(a, out), {"x": self.import_(src), "r": residual})
        self.assertEqual(self.read(result["y"]), b"q" * 16)

    def test_device_readback_is_never_hidden_inside_priced_boundary(self):
        graph = self.graph()
        slot = self.allocate(0, 1, readback=self.read)
        with self.assertRaisesRegex(ValueError, "explicit device readback"):
            graph.bind_endpoint("x", self.storage(slot, "x"), slot)

    def test_timing_geometry_and_destination_permission_admitted_before_execution(self):
        graph = self.graph(reserved=(64, 16, 48, 16))
        src = self.allocate(0, 1, capacity=32)
        q, y = (self.allocate(0, i) for i in (2, 3))
        a, mid, out = tuple(((name, self.storage(slot, name)),) for name, slot in (("x", src), ("q", q), ("y", y)))
        original = ({"x": src}, {"q": q})
        price = self.price(graph, 0, 1, "region-0", a, mid, slots=original)
        with self.assertRaisesRegex(ValueError, "unbound or unmeasured"):
            graph.register_endpoint_region(0, 1, "region-0", a, mid, PROOF, lambda _: PROOF, price,
                                           owner="provider", capabilities=CAPS,
                                           slots=({"x": replace(src, offset=16)}, {"q": q}),
                                           preflight=lambda: True, fence=lambda _: True)
        self.region(graph, 0, a, mid, {"x": src}, {"q": q})
        self.region(graph, 1, mid, out, {"q": q}, {"y": y})
        program = graph.compile(a, out)
        self.import_(y)
        with self.assertRaisesRegex(ValueError, "read-only"):
            self.invoke(program, {"x": self.import_(src)})
        self.assertEqual(self.calls, [])

    def test_native_region_can_publish_a_current_endpoint_after_a_real_fence(self):
        graph = self.graph(reserved=(64, 16, 48, 16))
        src, q, y = (self.allocate(0, n) for n in (100, 101, 102))
        a, mid, out = tuple(((name, self.storage(slot, name)),) for name, slot in (("x", src), ("q", q), ("y", y)))
        src_view, q_view = (NativeView(0, i, 0, 16) for i in (1, 2))
        kernel = Kernel(Signature("test", ("f32", "f32"), ("row", "row")), "test", (BUFFER, BUFFER),
                        4, 16, frozenset(("cl",)), lambda _: (16, 16))
        commands = (Launch(0, kernel, (src_view, q_view)), Wait(0))
        native = Mock(spec=Native, replay=True, session=SimpleNamespace(value=src.allocation.session),
                      owner_thread=get_ident())
        native.graphs = {commands: 12}
        native.open_epoch, native.data_allocations = object(), 2
        native.extents = {(0, 1): 16, (0, 2): 16}
        native.location.side_effect = lambda v: (v.owner, v.allocation + 99, v.offset)
        native.kernels = {(0, "test"): _ImageBinding(13, "cl", PROOF, 0, (4, 16, (BUFFER, BUFFER)))}
        before = dict(failed=0, closing=0, pending_mask=0, ambiguous_mask=0, status=0, sdk=0, pd_mask=1,
                      pinned_mask=1, launches=0, launch_attempts=0, waits=0, copy_bytes=0, h2d_bytes=0,
                      d2h_bytes=0, code_h2d_bytes=0, code_d2h_bytes=0, allocations=0, releases=0, bindings=0)
        after = dict(before, launches=1, launch_attempts=1, waits=1)
        native.report.side_effect = [before, after, after]
        native.execute.side_effect = lambda _: self.buffers[q.allocation].__setitem__(slice(None), b"q" * 16)
        types = {name: ("f32", (1, 4), 16) for name in ("x", "q")}
        binding = NativeRegion(native, "provider", commands, {"x": src_view}, {"q": q_view}, source_pin=PROOF,
                               operations=(graph.nodes[0].op,), tensor_types=types, contract="test", _prepared=_PREPARED)
        slots = ({"x": src}, {"q": q})
        cost = Cost(graph.endpoint_scope(0, 1, "native", a, mid, binding.implementation, slots=slots), PROOF,
                    (Interval(3),), (0, 0, 0, 0))
        binding.completion = lambda: None
        with self.assertRaisesRegex(ValueError, "readback"):
            graph.register_native(0, 1, "native", a, mid, binding, cost, capabilities=CAPS, slots=slots)
        binding.completion = None
        graph.register_native(0, 1, "native", a, mid, binding, cost, capabilities=CAPS, slots=slots)
        self.region(graph, 1, mid, out, {"q": q}, {"y": y})
        result, audits = self.invoke(graph.compile(a, out), {"x": self.import_(src)})
        self.assertEqual(self.read(result["y"]), b"r" * 16)
        self.assertEqual(self.calls[0][1].allocation, q.allocation)
        self.assertTrue(all(audit.passed for audit in audits))
        native.execute.assert_called_once_with(commands)
