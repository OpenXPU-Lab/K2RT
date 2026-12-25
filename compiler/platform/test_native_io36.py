# SPDX-License-Identifier: Apache-2.0
"""Host-only ABI and route competition. No device or hardware price is used."""
import ctypes as c
from hashlib import sha256
from pathlib import Path
from threading import get_ident
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from compiler.portfolio import Limits, Op, View, digest
from compiler.v04.commands import View as NativeView
from runtime.endpoints36 import Allocation, EndpointLease, Space
from runtime.native import Native, Report
from .mixed22 import Cost, Interval
from .mixed35 import EndpointStorage, Graph, Node, Storage, Tensor
from .native_io36 import register_native_io
from .resident36 import EndpointSlot, Movement


PIN = digest("offline only")


class NativeBoundary(TestCase):
    def setUp(self):
        self.native = n = Native.__new__(Native)
        n.lib = SimpleNamespace(_name=__file__)
        n.owner_thread, n.session = get_ident(), c.c_void_p(43)
        n.open_epoch, n.data_allocations = object(), 3
        n.buffers = {(0, i): 100 + i for i in range(3)}
        n.extents = {key: 64 for key in n.buffers}
        self.arrays = {handle: bytearray(64) for handle in n.buffers.values()}
        self.state = Report(pd_mask=1, pinned_mask=1)
        self.inject = False

        def abi(op, session, *args):
            if op == "report_state":
                c.memmove(args[0], c.byref(self.state), c.sizeof(Report))
                return
            pd, handle, offset, host, size = args
            self.assertEqual((session.value, pd, offset, size), (43, 0, 8, 16))
            data = self.arrays[handle]
            if op == "upload":
                data[offset:offset+size] = c.string_at(host, size)
                self.state.h2d_bytes += size
                if self.inject:
                    self.state.d2h_bytes += size
            else:
                self.assertEqual(op, "download")
                c.memmove(host, bytes(data[offset:offset+size]), size)
                self.state.d2h_bytes += size

        n.call = abi
        self.lease = EndpointLease()
        self.slots = {}
        for i, name in enumerate("xqy"):
            allocation = Allocation(Space.HBM, 0, 0, "owner", 43, 1, 100+i, 64)
            self.lease.register(allocation, attest=lambda a: a.handle in self.arrays)
            self.slots[name] = EndpointSlot(allocation, 8, 16, "f32", (1, 4), "row")

    def graph(self, local_cost):
        def edge(name, device=True):
            storage = (EndpointStorage(View("row", "pd0"), 0, "owner", 16, True, name)
                       if device else Storage(View("row", "host"), None, None, 16))
            return ((name, storage),)

        caps = frozenset(("test",))
        x, q, y = (Tensor(name, (1, 4), "f32") for name in "xqy")
        nodes = (Node("a", Op("a", x.shape, "f32", PIN), ("x",), q),
                 Node("b", Op("b", x.shape, "f32", PIN), ("q",), y))
        graph = Graph(nodes, (x,), ("y",), Limits("test", caps, frozenset(("exact",)), (192,)),
                      resident_key=PIN, reserved=(192,), endpoint_lease=self.lease)
        stack = {role: (__file__, sha256(Path(__file__).read_bytes()).hexdigest())
                 for role in ("native", "owner", "xre")}

        def price(implementation, scope):
            return Cost(scope, PIN, (Interval(0, communication=4),), (0,))

        for index, name, direction in ((0, "x", Movement.H2D), (2, "y", Movement.D2H)):
            src, dst = edge(name), edge(name, False)
            if direction is Movement.H2D:
                src, dst = dst, src
            with patch("compiler.platform.native_io36._verify_mapped_stack") as verifier:
                register_native_io(graph, index, direction.value, src, dst, native=self.native, name=name,
                                   view=NativeView(0, index, 8, 16), slot=self.slots[name], movement=direction,
                                   stack=stack, capabilities=caps, price=price)
                verifier.assert_called_once()

        def identity(region):
            read, = region.reads.values()
            write, = region.writes.values()
            self.arrays[write.allocation.handle][8:24] = self.arrays[read.allocation.handle][8:24]
            return PIN

        for i, (a, b) in enumerate(("xq", "qy")):
            slots = ({a: self.slots[a]}, {b: self.slots[b]})
            scope = graph.endpoint_scope(i, i+1, a, edge(a), edge(b), PIN, slots=slots)
            graph.register_endpoint_region(i, i+1, a, edge(a), edge(b), PIN, identity,
                                           Cost(scope, PIN, (Interval(local_cost),), (0,)),
                                           owner="owner", capabilities=caps, slots=slots,
                                           preflight=lambda: True, fence=lambda _: True)
        source, target = edge("x", False), edge("y", False)
        # A complete competing host-boundary provider. The planner must charge both copies.
        scope = graph.scope(0, 2, "whole", source, target, PIN)
        graph.register(0, 2, "whole", source, target, PIN, lambda *_: self.fail("unselected provider"),
                       Cost(scope, PIN, (Interval(13),), (0,)), owner="other", capabilities=caps)
        return graph.compile(source, target)

    def run_once(self, program):
        return program.execute({"x": bytes(range(16))}, admission=lambda *_: True, validate=lambda *_: True)

    def test_price_includes_both_explicit_copies_and_fresh_content_per_request(self):
        self.assertEqual(self.graph(3).plan.recipes, ("whole",))
        program = self.graph(2)
        self.assertEqual(program.plan.recipes, ("h2d", "x", "q", "d2h"))
        self.assertEqual(program.plan.score_ns, 12)
        for _ in range(2):
            values, _ = self.run_once(program)
            self.assertEqual(values, {"y": bytes(range(16))})
        self.assertEqual((self.state.h2d_bytes, self.state.d2h_bytes), (32, 32))

    def test_stale_session_or_shadowed_slot_blocks_before_upload(self):
        program = self.graph(2)
        self.native.data_allocations += 1
        with self.assertRaisesRegex(ValueError, "identity drift"):
            self.run_once(program)
        self.native.data_allocations -= 1
        self.native.open_epoch = object()
        with self.assertRaisesRegex(ValueError, "identity drift"):
            self.run_once(program)
        self.assertEqual(self.state.h2d_bytes, 0)

    def test_extra_io_stops_successors(self):
        self.inject = True
        with self.assertLogs(level="ERROR"), self.assertRaisesRegex(ValueError, "traffic"):
            self.run_once(self.graph(2))
        self.assertTrue(self.lease.held)
        self.assertEqual(self.state.h2d_bytes, 16)
        self.assertEqual(self.arrays[101], bytes(64))
