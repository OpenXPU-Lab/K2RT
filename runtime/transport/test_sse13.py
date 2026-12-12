# SPDX-License-Identifier: Apache-2.0
"""Exercise overlap and completion ownership without a driver or a device."""

from threading import Event, get_ident
import unittest

from .fabric9 import Access, Allocation, Copy, Identity
from .latency10_test import OwnerDouble
from .sse13 import HostOverlap


class OverlapTests(unittest.TestCase):
    def setUp(self):
        identity = Identity("card", "driver", "sdk")
        a, b = [Allocation(identity, pd, "HBM", "owner", "lease", 8192) for pd in (0, 1)]
        self.copies = [Copy(a, b, 0, 0, 4096)]
        self.access = Access(identity, "owner", "enabled", allow_edma=True)

    def test_host_work_runs_inside_owner_completion_interval_and_reuses_worker(self):
        owner = OwnerDouble()
        caller = get_ident()
        workers = []
        complete = owner.complete
        completed = Event()
        started = Event()

        def wait_for_host(lease, ticket):
            self.assertEqual(get_ident(), caller)
            self.assertTrue(started.wait(2))
            completed.set()
            return complete(lease, ticket)

        def prepare(payload):
            workers.append(get_ident())
            started.set()
            if not completed.wait(2):
                raise TimeoutError("owner completion did not overlap")
            return payload[::-1]

        owner.complete = wait_for_host
        with HostOverlap() as engine:
            for _ in range(2):
                started.clear()
                completed.clear()
                report = engine.run(owner, self.copies, self.access, prepare, b"sample")
                self.assertEqual(report.prepared, b"elpmas")
                self.assertEqual(report.receipts[0].sse_acknowledged, tuple(self.copies))
                self.assertLessEqual(report.transfer_ns[0], report.preparation_ns[0])
                self.assertGreater(report.overlap_ns, 0)
        self.assertEqual(len(set(workers)), 1)
        self.assertNotEqual(workers[0], caller)
        self.assertEqual(owner.events, ["retain", "wait", "submit", "complete", "release"] * 2)

    def test_failure_holds_transport_and_does_not_queue_host_work(self):
        for fail in ("submit", "receipt", "ack"):
            with self.subTest(fail=fail):
                owner = OwnerDouble()
                owner.route = "edma" if fail == "receipt" else None
                owner.acks = fail != "ack"
                owner.fail_submit = fail == "submit"
                run = Event()
                finish = Event()

                def prepare(payload):
                    run.set()
                    if not finish.wait(2):
                        raise TimeoutError("test preparation did not retire")
                    return payload

                with HostOverlap() as engine:
                    try:
                        with self.assertRaises((RuntimeError, OSError)):
                            engine.run(owner, self.copies, self.access, prepare, b"held")
                        self.assertTrue(run.wait(2))
                        self.assertEqual(owner.events[-1], "hold")
                        self.assertNotIn("release", owner.events)
                        with self.assertRaisesRegex(RuntimeError, "unavailable"):
                            engine.run(OwnerDouble(), self.copies, self.access, prepare, b"queue")
                    finally:
                        finish.set()

    def test_invalid_route_does_not_start_host_and_host_failure_retires_verified_copy(self):
        owner = OwnerDouble()
        started = Event()

        def prepare(payload):
            started.set()
            return bytearray(payload)

        with HostOverlap() as engine:
            with self.assertRaises(ValueError):
                engine.run(owner, self.copies, Access(self.access.identity, "owner"), prepare, b"bad")
            self.assertEqual(owner.events, [])
            self.assertFalse(started.is_set())
            with self.assertRaisesRegex(TypeError, "immutable"):
                engine.run(owner, self.copies, self.access, prepare, b"mutable output")
        self.assertTrue(started.is_set())
        self.assertEqual(owner.events, ["retain", "wait", "submit", "complete", "release"])
