"""Boundary tests for state ownership, budget admission and quarantine."""

import unittest

import numpy as np

from compiler.v01.graph import require
from runtime.scheduler.chain import DomainBudget, HostLink
from runtime.scheduler.resident_queue import AmbiguousCompletion

from . import Builder, Compiler, default_registry
from .conversation import MockConversation
from .placement import plan_placement


def fixture():
    def infer(tensors, attrs):
        require(len(tensors) == 1 and not attrs, 'one input required')
        return tensors[0]

    def maybe_fail(args, out, attrs):
        if np.any(args[0] < 0):
            raise AmbiguousCompletion('sentinel Mock submission interrupted')
        np.copyto(out, args[0])

    registry = default_registry()
    registry.register('qa_fault_on_negative', infer, maybe_fail, routes=('mock',), revision='test/v1')
    b = Builder()
    past = b.input('past', ('P', 16))
    current = b.input('current', ('T', 16))
    new = b.emit('cache_append', past, current, name='present')
    boundary = b.emit('scale', current, name='boundary', factor=1)
    output = b.emit('qa_fault_on_negative', boundary, name='published')
    return Compiler(registry), b.finish(output, new)


def inputs(past=0, value=1):
    return {'past': np.zeros((past, 16), dtype=np.float32), 'current': np.full((1, 16), value, dtype=np.float32)}


class MockConversationTests(unittest.TestCase):
    def setUp(self):
        self.compiler, self.graph = fixture()
        self.budgets = (DomainBudget(16384), DomainBudget(16384))
        self.link = HostLink(32, 1000000, 1000000)
        self.domains = (0, 0, 1)
        self.initial = self.compiler.compile(self.graph, inputs())

    def session(self, budgets=None):
        return MockConversation(self.initial, budgets or self.budgets, {'past': 'present'},
                                placement=self.domains, host_link=self.link)

    def test_retained_state_budget_rejected_without_eviction(self):
        placement = plan_placement(self.initial, self.budgets, placement=self.domains, host_link=self.link)
        budgets = (DomainBudget(placement.peak_bytes[0] + 64), self.budgets[1])
        with self.session(budgets) as session:
            session.run('first', self.initial, inputs())
            previous = session.state_digests('first')
            next_inputs = inputs(past=1)
            next_plan = self.compiler.compile(self.graph, next_inputs)
            with self.assertRaisesRegex(MemoryError, 'retained state exceeds'):
                session.run('first', next_plan, next_inputs)
            self.assertEqual(previous, session.state_digests('first'))
            self.assertEqual([0, 0], [s['live'] for s in session.release()])

    def test_uncertain_submission_holds_only_affected_owner_then_recovers(self):
        with self.session() as session:
            session.run('first', self.initial, inputs())
            failing = inputs(past=1, value=-1)
            next_plan = self.compiler.compile(self.graph, failing)
            with self.assertRaisesRegex(AmbiguousCompletion, 'sentinel Mock'):
                session.run('first', next_plan, failing)
            self.assertEqual(set(session._owners.quarantined), {1})
            with self.assertRaisesRegex(ValueError, 'conversation is closed'):
                session.run('other', self.initial, inputs())
            session.recover(1)
            self.assertEqual(session._owners.quarantined, {})


if __name__ == '__main__':
    unittest.main()
