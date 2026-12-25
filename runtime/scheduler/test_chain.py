import struct
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier, Lock
from time import monotonic, sleep

from auto_queue import open_queue
from chain import AmbiguousCompletion, ChainQueue, DomainBudget, HostIO, HostLink, Stage, plan_chain
from mock_chain import BACKEND, MockLane
from resident_queue import PriorityRequest, ReplicaQueue

BUDGETS = (DomainBudget(960, reserved=64),) * 2
LINK = HostLink(staging_bytes=48, d2h_bytes_per_second=800_000_000,
                h2d_bytes_per_second=600_000_000, chunk_overhead_ns=1500)
HOST_IO = HostIO(h2d_bytes_per_second=1_000_000_000, d2h_bytes_per_second=1_000_000_000,
                 copy_overhead_ns=20)
STAGES = (Stage("first", 130, weight_bytes=200, state_bytes=80, scratch_bytes=70),
          Stage("second", 130, weight_bytes=200, state_bytes=80, scratch_bytes=70))
INPUT = struct.pack("<65h", *range(30000, 30065))
WEIGHTS = {"first": struct.pack("<hh", 7, -120) + b"f" * 196,
           "second": struct.pack("<hh", -3, 450) + b"s" * 196}
EXPECTED = struct.pack("<65H", *((-21 * n + 810) % 65536 for n in range(30000, 30065)))


def mock_queue(budgets=BUDGETS, host_link=LINK, fault=None, backend=BACKEND):
    lanes = {}

    def create(pd):
        budget = budgets[pd]
        lanes[pd] = MockLane(pd, budget.capacity - budget.reserved, fault)
        return lanes[pd]

    return ChainQueue(budgets, create, backend=backend, host_link=host_link, host_io=HOST_IO), lanes


class TestChain(unittest.TestCase):
    def test_capacity_route_and_residency(self):
        with self.assertRaisesRegex(MemoryError, "without an admitted"):
            plan_chain(BUDGETS, STAGES, len(INPUT))
        choose = lambda budgets, **kwargs: plan_chain(budgets, STAGES, len(INPUT), host_link=LINK, **kwargs)
        plan = choose(BUDGETS)
        self.assertEqual(plan.domains, (0, 1))
        self.assertEqual(plan.peak_bytes, (960, 960))
        self.assertEqual(plan.new_weight_bytes, (200, 200))
        self.assertEqual(plan.state_bytes, (128, 128))
        self.assertEqual(plan.handoffs[0].payload_bytes, 130)
        self.assertEqual(plan.handoffs[0].chunks, 3)
        self.assertEqual(plan.handoffs[0].estimated_ns, 4880)
        self.assertEqual(choose(BUDGETS, pins={"first": 1}).domains, (1, 0))
        ample = (DomainBudget(1500, ready_ns=100), DomainBudget(1500))
        self.assertEqual(choose(ample).domains, (1, 1))
        ample = (DomainBudget(1500),) * 2
        self.assertEqual(choose(ample, resident=({}, {"first": 200})).domains, (1, 1))
        self.assertEqual(choose((replace(ample[0], healthy=False), ample[1])).domains, (1, 1))
        with self.assertRaises(MemoryError):
            choose((replace(BUDGETS[0], healthy=False), BUDGETS[1]))

    def test_explicit_ingress_cost_prefers_resident_despite_shorter_peer_queue(self):
        budgets = (DomainBudget(1500, ready_ns=2), DomainBudget(1500))
        resident = ({"first": 200, "second": 200}, {})
        uncalibrated = plan_chain(budgets, STAGES, len(INPUT), resident=resident)
        self.assertEqual(uncalibrated.domains, (1, 1))
        self.assertIsNone(uncalibrated.host_io_estimate)
        self.assertEqual(uncalibrated.new_weight_bytes, (0, 400))
        calibrated = plan_chain(budgets, STAGES, len(INPUT), resident=resident, host_io=HOST_IO)
        self.assertEqual(calibrated.domains, (0, 0))
        self.assertEqual(calibrated.host_io_estimate.weight_h2d_ns, (0, 0))
        self.assertEqual(calibrated.host_io_estimate.input_h2d_ns, 150)
        self.assertEqual(calibrated.host_io_estimate.output_d2h_ns, 150)
        self.assertEqual(calibrated.estimated_completion_ns, 304)
        cold = plan_chain(budgets, STAGES, len(INPUT), resident=resident, host_io=HOST_IO,
                          pins={"first": 1})
        self.assertEqual(cold.host_io_estimate.weight_h2d_ns, (0, 440))

    def test_mock_executes_transfers_and_reclaims(self):
        queue, lanes = mock_queue()
        try:
            cold, plan, first = queue.run(STAGES, INPUT, WEIGHTS)
            warm, warm_plan, second = queue.run(STAGES, INPUT, WEIGHTS)
            self.assertEqual(cold, EXPECTED)
            self.assertEqual(warm, EXPECTED)
            self.assertEqual(warm_plan.new_weight_bytes, (0, 0))
            self.assertEqual(first["h2d_bytes"], [330, 330])
            self.assertEqual(second["h2d_bytes"], [130, 130])
            for receipt in (first, second):
                self.assertEqual(receipt["d2h_bytes"], [130, 130])
                self.assertEqual(receipt["handoff_chunks"], 3)
                self.assertEqual(receipt["peak_host_staging_bytes"], 48)
                self.assertEqual(receipt["stages_completed"], 2)
            for pd, lane in lanes.items():
                self.assertEqual(lane.counters["peak"] + BUDGETS[pd].reserved, plan.peak_bytes[pd])
                self.assertEqual(lane.counters["allocations"] - lane.counters["frees"], 1)
                self.assertEqual(lane.counters["live"], 256)
                self.assertEqual(lane.counters["h2d_bytes"], 460)
                self.assertEqual(lane.counters["d2h_bytes"], 260)
                self.assertEqual(lane.counters["launches"], 2)
            self.assertEqual([v for kind, v in lanes[0].events if kind == "d2h"], [48, 48, 34] * 2)
            self.assertEqual([v for kind, v in lanes[1].events if kind == "h2d"], [200, 48, 48, 34, 48, 48, 34])
            changed = dict(WEIGHTS, second=b"bad!" + b"s" * 196)
            with self.assertRaisesRegex(ValueError, "rebound"):
                queue.run(STAGES, INPUT, changed)
        finally:
            queue.close()
        for lane in lanes.values():
            self.assertEqual(lane.counters["live"], 0)
            self.assertEqual(lane.counters["allocations"], lane.counters["frees"])

    def test_failed_pd_quarantined_and_healthy_peer_reclaimed(self):
        queue, lanes = mock_queue(fault="second")
        with self.assertRaisesRegex(AmbiguousCompletion, "PD1"):
            queue.run(STAGES, INPUT, WEIGHTS)
        self.assertEqual(queue.quarantined_domains, (1,))
        with self.assertRaisesRegex(RuntimeError, "retired"):
            queue.run(STAGES, INPUT, WEIGHTS)
        queue.close()
        self.assertEqual(lanes[0].counters["live"], 0)
        self.assertEqual(lanes[1].counters["live"], 896)
        self.assertFalse(lanes[1].closed)
        good, survivors = mock_queue((DomainBudget(960, healthy=False), DomainBudget(1500)), host_link=None)
        try:
            actual, plan, receipt = good.run(STAGES, INPUT, WEIGHTS)
            self.assertEqual(actual, EXPECTED)
            self.assertEqual(plan.domains, (1, 1))
            self.assertEqual(receipt["handoff_chunks"], 0)
        finally:
            good.close()
        self.assertEqual(tuple(survivors), (1,))

    def test_invalid_factory_and_foreign_pd_handles(self):
        with self.assertRaisesRegex(ValueError, "unexpected execution backend"):
            mock_queue(backend="sdk")
        first, second = MockLane(0, 128), MockLane(1, 128)
        a, b = first.allocate(1), second.allocate(1)
        self.assertEqual(a.offset, b.offset)
        with self.assertRaisesRegex(ValueError, "foreign"):
            second.write(a, 0, b"x")
        with self.assertRaisesRegex(ValueError, "exceeds"):
            second.write(b, 0, b"too long")
        first.close()
        second.close()

    def test_concurrent_callers_admit_one_chain_at_a_time(self):
        queue, lanes = mock_queue()
        try:
            start = Barrier(4)

            def call():
                start.wait(timeout=5)
                return queue.run(STAGES, INPUT, WEIGHTS)

            with ThreadPoolExecutor(4) as threads:
                replies = [future.result(timeout=10) for future in [threads.submit(call) for _ in range(4)]]
            self.assertEqual([result for result, _, _ in replies], [EXPECTED] * 4)
            self.assertEqual(sorted(sum(plan.new_weight_bytes) for _, plan, _ in replies), [0, 0, 0, 400])
            self.assertEqual([lane.counters["peak"] for lane in lanes.values()], [896, 896])
        finally:
            queue.close()


class TestReplicaAdmission(unittest.TestCase):
    def test_normal_open_queue_honors_priorities_and_stable_results(self):
        order = []

        class Lane:
            def __init__(self, pd): self.pd = pd
            def run(self, number):
                order.append(number)
                return {"square": number * number}
            def close(self): pass

        queue, _ = open_queue(Lane, (320, 0), 256, 4, "key")
        try:
            reply = queue.run([(1,), PriorityRequest((2,), 7), PriorityRequest((3,), 7), (4,)])
        finally:
            queue.close()
        self.assertEqual(order, [2, 3, 1, 4])
        self.assertEqual([r["square"] for r in reply["requests"]], [1, 4, 9, 16])

    def test_two_lanes_execute_concurrently_and_stop_when_a_lane_fails(self):
        entered = Barrier(2)
        entered_lanes = []
        closed = []
        guard = Lock()

        class Lane:
            def __init__(self, pd): self.pd = pd
            def run(self, job):
                with guard:
                    entered_lanes.append((self.pd, job))
                entered.wait(timeout=5)
                if self.pd == 1:
                    raise ValueError("lane command failure")
                expires = monotonic() + 5
                while not queue.failed:
                    if monotonic() >= expires:
                        raise TimeoutError("fault was not observed")
                    sleep(.001)
                return {"result": job + 1}
            def close(self): closed.append(self.pd)

        queue = ReplicaQueue((0, 1), Lane)
        try:
            with self.assertRaisesRegex(ValueError, "lane command failure"):
                queue.run([(0,), (1,), (2,)])
            self.assertEqual(sorted(entered_lanes), [(0, 0), (1, 1)])
            with self.assertRaisesRegex(RuntimeError, "retired"):
                queue.run([(3,)])
        finally:
            queue.close()
        self.assertEqual(closed, [0, 1])


if __name__ == "__main__":
    unittest.main()
