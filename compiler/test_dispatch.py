# SPDX-License-Identifier: Apache-2.0
"""CPU checks for evidence-bound placement and bridge scheduling."""

from hashlib import sha256
import unittest
from unittest.mock import patch

from . import dispatch
from .dispatch import Binding, Task, schedule
from .portfolio import Limits, Offer, Op, View


def pin(name):
    return sha256(name.encode()).hexdigest()


def compute(name, view, *, inputs=(), engines=None, ns=1, setup=0, peak=(0, 0, 0, 0)):
    operation = Op(name, (1,), "i8", pin(name))
    offer = Offer(name, (operation,), view, view, "test", frozenset(), "exact", peak, (ns,),
                  pin(name), setup_ns=setup)
    return Binding(offer, engines or (view.placement,), inputs)


def move(name, value, source, target, *, engines=("dma",), ns=1, setup=0, peak=(0, 0, 0, 0),
         requires=frozenset()):
    offer = Offer(name, (), source, target, "test", requires, "exact", peak, (ns,), pin(name),
                  setup_ns=setup, boundary=value)
    return Binding(offer, engines)


def limits(budget=(32, 32, 32, 32), *, requests=1):
    return Limits("test", frozenset(("sse",)), frozenset(("exact",)), budget, requests)


def task(binding, *deps):
    return Task(deps, (binding,), pin(binding.offer.recipe))


class TestDispatch(unittest.TestCase):
    def setUp(self):
        self.a, self.b, self.c, self.d = (View("packed", f"pd{p}") for p in range(4))

    def test_approved_move_requires_exact_boundary_and_proof(self):
        from dataclasses import replace
        from .registry import Catalog, Provider, manifest
        from .portfolio import digest

        artifact = pin("artifact")
        required = frozenset((artifact,))
        scope = replace(limits(),capabilities=required)
        a = task(compute("source",self.a))
        b = task(compute("consumer",self.b,inputs=(self.b,)),0)
        bridge = move("bridge",a.value,self.a,self.b,requires=required,ns=5)
        def qualified(t):
            binding, = t.alternatives
            offer = replace(binding.offer,requires=required)
            return replace(t,alternatives=(replace(binding,offer=offer),))
        a,b = qualified(a),qualified(b)
        providers = tuple(Provider(None,c.offer,None,c.offer.recipe,artifact,"operator")
                          for c in (*a.alternatives,bridge,*b.alternatives))
        catalog = Catalog(providers,scope,"native",digest(manifest(providers,scope,"native")))
        cheap = move("unapproved",a.value,self.a,self.b,requires=required)
        plan = schedule((a,b),scope,iter((cheap,bridge)),catalog=catalog)
        self.assertEqual([dict(x)["impl_id"] for x in plan.providers],["source","bridge","consumer"])
        self.assertEqual(plan.finish_ns,7)
        for stale in (cheap,replace(bridge,offer=replace(bridge.offer,boundary=pin("drift"))),
                      replace(bridge,offer=replace(bridge.offer,proof=pin("changed")))):
            with self.assertRaisesRegex(ValueError,"no placement"):
                schedule((a,b),scope,(stale,),catalog=catalog)

    def test_capacity_tradeoff_inside_one_join_even_at_width_one(self):
        a, b, c, d = self.a, self.b, self.c, self.d
        first = task(compute("first", a))
        second = task(compute("second", b))
        third = task(compute("third", c, peak=(0, 0, 1, 0)))
        join = task(compute("join", d, inputs=(d, d, d), peak=(2, 1, 0, 1)), 0, 1, 2)
        quick = move("quick", first.value, a, d, peak=(8, 0, 0, 1))
        small = move("small", first.value, a, d, ns=2, peak=(2, 0, 0, 1))
        required = move("required", second.value, b, d, peak=(5, 0, 0, 1))
        last = move("last", third.value, c, d, peak=(1, 0, 0, 1))
        result = schedule((first, second, third, join), limits((10, 1, 1, 4)),
                          (quick, small, required, last), width=1)
        self.assertEqual(result.footprint, (10, 1, 1, 4))
        self.assertEqual([edge.choice.offer.recipe for edge in result.timeline if edge.producer >= 0],
                         ["small", "required", "last"])
        self.assertEqual(result.finish_ns, 6)
        with self.assertRaisesRegex(ValueError, "capacity"):
            schedule((first, second, third, join), limits((9, 1, 1, 4)),
                     (quick, small, required, last))

    def test_engine_clocks_keep_equally_fast_bridges_distinct(self):
        a, b, c = self.a, self.b, self.c
        first = task(compute("first", a, ns=2))
        second = task(compute("second", b, ns=2))
        join = task(compute("join", c, inputs=(c, c), setup=1), 0, 1)
        shared = move("shared", first.value, a, c, engines=("dma-common",), ns=4, setup=1)
        independent = move("independent", first.value, a, c, engines=("dma-private",), ns=4, setup=1)
        required = move("required", second.value, b, c, engines=("dma-common", "host"), ns=4, setup=1)
        result = schedule((first, second, join), limits(), (shared, independent, required),
                          ready={"host": 3})
        self.assertEqual([(r.choice.offer.recipe, r.begin, r.end) for r in result.timeline],
                         [("first", 0, 2), ("second", 0, 2), ("independent", 2, 7),
                          ("required", 3, 8), ("join", 8, 10)])
        serial = schedule((first, second, join), limits(), (shared, required), ready={"host": 3})
        self.assertEqual([(r.begin, r.end) for r in serial.timeline[2:]], [(2, 7), (7, 12), (12, 14)])
        self.assertEqual(serial.finish_ns, 14)

    def test_scope_replica_sharing_to_one_producer_even_with_equal_values(self):
        a, b = self.a, self.b
        first = task(compute("first", a, ns=2))
        second = Task((), (compute("second", a, ns=2),), first.value)
        graph = (first, second, task(compute("left", b, inputs=(b,)), 0),
                 task(compute("right", b, inputs=(b,)), 0), task(compute("other", b, inputs=(b,)), 1))
        edge = move("copy", first.value, a, b, peak=(0, 3, 0, 0))
        result = schedule(graph, limits(), (edge,))
        copies = [reservation for reservation in result.timeline if reservation.producer >= 0]
        self.assertEqual([r.producer for r in copies], [0, 1])
        self.assertEqual(result.footprint, (0, 6, 0, 0))
        self.assertEqual(result, schedule(graph, limits(), (edge,)))
        for reservation in result.timeline:
            if reservation.task >= 2 and reservation.producer < 0:
                dep, = graph[reservation.task].deps
                self.assertGreaterEqual(reservation.begin, next(r.end for r in copies if r.producer == dep))

    def test_reject_unadmitted_moves_and_invalid_queue_input(self):
        a, b = self.a, self.b
        source = task(compute("source", a))
        consumer = task(compute("consumer", b, inputs=(b,)), 0)
        graph = (source, consumer)
        eligible = move("eligible", source.value, a, b)
        for wrong in ((), (move("wrong-value", pin("other"), a, b),),
                      (move("wrong-layout", source.value, a, View("other", b.placement)),),
                      (move("unsupported", source.value, a, b, requires=frozenset(("absent",))),)):
            with self.subTest(moves=wrong), self.assertRaisesRegex(ValueError, "measured transfers"):
                schedule(graph, limits(), wrong)
        with self.assertRaisesRegex(ValueError, "non-transfer"):
            schedule(graph, limits(), (source.alternatives[0],))
        with self.assertRaisesRegex(ValueError, "dependency order"):
            schedule((consumer, source), limits(), (eligible,))
        with self.assertRaisesRegex(ValueError, "queue clocks"):
            schedule(graph, limits(), (eligible,), ready={"dma": -1})
        with self.assertRaisesRegex(ValueError, "one DAG"):
            schedule(graph, limits(requests=2), (eligible,))
        with self.assertRaisesRegex(ValueError, "one DAG"):
            schedule(graph, limits(), (eligible,), width=0)

    def test_dominated_bridges_do_not_multiply_large_fan_in(self):
        a, b = self.a, self.b
        dependency_count, options = 12, 8
        roots = tuple(task(compute(f"root{index}", a)) for index in range(dependency_count))
        join = task(compute("many-input-join", b, inputs=(b,) * dependency_count), *range(dependency_count))
        bridges = tuple(move(f"move{index}-{cost}", root.value, a, b, ns=cost, peak=(0, cost, 0, 0))
                        for index, root in enumerate(roots) for cost in range(1, options + 1))
        calls = []
        reserve = dispatch._Placement.reserve

        def count_reservation(placement, *args):
            calls.append(args[0])
            return reserve(placement, *args)

        with patch.object(dispatch._Placement, "reserve", count_reservation):
            result = schedule(roots + (join,), limits((0, 128, 0, 0)), bridges)
        self.assertEqual(len(calls), dependency_count * (options + 1) + 1)
        self.assertEqual(len(result.timeline), dependency_count * 2 + 1)
        self.assertEqual(result.footprint, (0, dependency_count, 0, 0))
        self.assertEqual(result.finish_ns, dependency_count + 2)


if __name__ == "__main__":
    unittest.main()
