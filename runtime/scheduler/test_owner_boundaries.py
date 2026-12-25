"""Exercise observer interruption independently of the CPU mock owner thread."""
from concurrent.futures import Future
from struct import pack
from threading import Event
import unittest
from unittest.mock import patch

from chain import AmbiguousCompletion, ChainQueue, DomainBudget, Stage
from mock_chain import BACKEND, MockLane


def make_queue(lane_type, fault=None):
    lanes = {}

    def create(pd):
        lanes[pd] = lane_type(pd, 256, fault=fault)
        return lanes[pd]

    queue = ChainQueue((DomainBudget(256), DomainBudget(256, healthy=False)), create, backend=BACKEND)
    return queue, lanes[0]


def run_stage(queue):
    return queue.run((Stage("stage", 2, weight_bytes=4),), pack("<h", 2), {"stage": pack("<hh", 3, 1)})


class TestOwnerBoundaries(unittest.TestCase):
    def test_interrupted_execute_wait_preserves_ambiguous_allocations(self):
        entered, finish = Event(), Event()

        class Lane(MockLane):
            def execute(self, *args):
                try:
                    return super().execute(*args)
                except AmbiguousCompletion:
                    entered.set()
                    if not finish.wait(5):
                        raise AssertionError("owner was left blocked")
                    raise

        queue, lane = make_queue(Lane, fault="stage")
        original_call = queue._owners.call

        def call(pd, method, *args):
            if method == "execute":
                with self.interrupt_wait(entered, finish):
                    return original_call(pd, method, *args)
            return original_call(pd, method, *args)

        try:
            with patch.object(queue._owners, "call", call), self.assertRaises(AmbiguousCompletion):
                run_stage(queue)
        finally:
            finish.set()
            queue.close()
        self.assertEqual(queue.quarantined_domains, (0,))
        self.assertEqual((lane.counters["launches"], lane.counters["frees"], lane.counters["live"]), (1, 0, 192))
        self.assertFalse(lane.closed)

    def test_interrupted_recovery_reobserves_the_same_close(self):
        entered, finish, closed = Event(), Event(), Event()
        calls = []
        certified = False

        class Lane(MockLane):
            def drain_quarantine(self):
                self._own()
                calls.append("drain")
                if certified:
                    entered.set()
                    if not finish.wait(5):
                        raise AssertionError("owner was left blocked")
                return certified

            def close(self):
                calls.append("close")
                super().close()
                closed.set()

        queue, lane = make_queue(Lane, fault="stage")
        with self.assertRaises(AmbiguousCompletion):
            run_stage(queue)
        queue.close()
        with self.assertRaisesRegex(RuntimeError, "completion still unproved"):
            queue.recover(0)
        self.assertEqual(lane.counters["frees"], 0)
        self.assertEqual(queue.quarantined_domains, (0,))
        certified = True
        try:
            with self.interrupt_wait(entered, finish), self.assertRaises(KeyboardInterrupt):
                queue.recover(0)
        finally:
            finish.set()
        self.assertTrue(closed.wait(5))
        queue.recover(0)
        self.assertEqual(calls, ["drain", "drain", "close"])
        self.assertEqual(queue.quarantined_domains, ())
        self.assertEqual((lane.counters["frees"], lane.counters["live"]), (3, 0))

    def test_interrupted_first_close_does_not_issue_a_second_close(self):
        entered, finish, closed = Event(), Event(), Event()
        calls = []

        class Lane(MockLane):
            def drain_quarantine(self):
                calls.append("drain")
                return True

            def close(self):
                calls.append("close")
                entered.set()
                if not finish.wait(5):
                    raise AssertionError("owner was left blocked")
                super().close()
                closed.set()

        queue, lane = make_queue(Lane)
        run_stage(queue)
        try:
            with self.interrupt_wait(entered, finish), self.assertRaisesRegex(RuntimeError, "disposal failed"):
                queue.close()
        finally:
            finish.set()
        self.assertTrue(closed.wait(5))
        self.assertEqual(queue.quarantined_domains, (0,))
        queue.recover(0)
        self.assertEqual(calls, ["close"])
        self.assertEqual(queue.quarantined_domains, ())
        self.assertEqual((lane.counters["frees"], lane.counters["live"]), (3, 0))

    def test_consuming_free_error_cannot_be_retried(self):
        frees = []

        class Lane(MockLane):
            def free(self, addr):
                frees.append(addr)
                super().free(addr)
                raise RuntimeError("consuming free error")

        queue, lane = make_queue(Lane)
        try:
            with self.assertRaisesRegex(RuntimeError, "consuming free error"):
                run_stage(queue)
        finally:
            queue.close()
        self.assertEqual(len(frees), 1)
        self.assertEqual(queue.quarantined_domains, (0,))
        self.assertFalse(lane.closed)

    def interrupt_wait(self, entered, finish):
        def interrupt(future, *args, **kwargs):
            self.assertTrue(entered.wait(5))
            self.assertFalse(future.done())
            finish.set()
            raise KeyboardInterrupt("observer interrupted with owner work outstanding")

        return patch.object(Future, "result", interrupt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
