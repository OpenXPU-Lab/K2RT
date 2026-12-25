# SPDX-License-Identifier: Apache-2.0
"""Static list scheduling for measured offers on independently leased resources.

Task indices are topological. A route explicitly lists the view required
from each producer. Movement requires its own admitted offer, never an
assumed flat address space. Footprints conservatively stay live through
retirement. Resource names include shared bottlenecks if concurrency is
unproven. All times are estimates, not hardware fences.
"""
from dataclasses import dataclass
from .portfolio import Offer, View, Registry, check, names


@dataclass(frozen=True)
class Binding:
    offer: Offer
    engines: tuple
    inputs: tuple = ()

    def __post_init__(self):
        check(isinstance(self.offer, Offer) and type(self.engines) is tuple and
              self.engines and names(*self.engines) and type(self.inputs) is tuple
              and all(isinstance(v, View) for v in self.inputs), "dispatch binding")


@dataclass(frozen=True)
class Task:
    deps: tuple
    alternatives: tuple
    value: str


@dataclass(frozen=True)
class Reservation:
    task: int
    choice: Binding
    begin: int
    end: int
    producer: int = -1


@dataclass(frozen=True)
class Schedule:
    timeline: tuple
    footprint: tuple
    finish_ns: int
    providers: tuple = ()


@dataclass(frozen=True)
class _Placement:
    finish: int
    traffic: int
    busy: dict
    replicas: dict
    footprint: tuple
    timeline: tuple

    def reserve(self, task, binding, earliest, producer=-1):
        offer = binding.offer
        begin = max(earliest, *(self.busy.get(engine, 0) for engine in binding.engines))
        end = begin + offer.ns + offer.setup_ns
        busy = self.busy | dict.fromkeys(binding.engines, end)
        value = task if producer < 0 else producer
        replicas = self.replicas | {(value, offer.target): end}
        footprint = tuple(a + b for a, b in zip(self.footprint, offer.peak, strict=True))
        traffic = self.traffic + (offer.ns if producer >= 0 else 0)
        return _Placement(max(self.finish, end), traffic, busy, replicas, footprint,
                          self.timeline + (Reservation(task, binding, begin, end, producer),))

    def dominates(self, other):
        return (self.finish <= other.finish and self.traffic <= other.traffic
                and all(a <= b for a, b in zip(self.footprint, other.footprint, strict=True))
                and all(end <= other.busy.get(engine, 0) for engine, end in self.busy.items())
                and all(view in self.replicas and self.replicas[view] <= when
                        for view, when in other.replicas.items()))


def _add_nondominated(frontier, placement):
    if any(other.dominates(placement) for other in frontier):
        return
    frontier[:] = [other for other in frontier if not placement.dominates(other)]
    frontier.append(placement)


def _placements(state, task, choice, tasks, copies, budget):
    # Keep enough space for the consumer while resolving its inputs.
    available = tuple(cap - size for cap, size in zip(budget, choice.offer.peak, strict=True))
    if any(size > cap for size, cap in zip(state.footprint, available, strict=True)):
        return
    needs = tuple(zip(tasks[task].deps, choice.inputs, strict=True))
    frontier = [state]
    for dep, target in needs:
        expanded = []
        for placement in frontier:
            if (dep, target) in placement.replicas:
                _add_nondominated(expanded, placement)
                continue
            for (node, source), when in placement.replicas.items():
                if node != dep:
                    continue
                for bridge in copies.get((tasks[dep].value, source, target), ()):
                    if all(a + b <= cap for a, b, cap in
                           zip(placement.footprint, bridge.offer.peak, available, strict=True)):
                        _add_nondominated(expanded, placement.reserve(task, bridge, when, dep))
        frontier = expanded
        if not frontier:
            return
    for placement in frontier:
        start = max((placement.replicas[key] for key in needs), default=0)
        yield placement.reserve(task, choice, start)


def schedule(tasks, limits, moves=(), *, ready=None, width=16, catalog=None):
    """Rank by downstream critical work, then search alternate placements.

    ready is earliest availability from a fresh queue snapshot. Call only
    for unsent work. No committed operation is moved. An independent copy
    engine can prefetch as soon as the producer and link are both free.
    Enumerate nondominated bridge combinations for each task before applying
    the beam width to complete placements.
    """
    import re
    check(tasks and type(width) is int and width >= 1 and limits.requests == 1, "one DAG per schedule")
    check(len(limits.contracts) == 1, "one numerical contract per DAG")
    clocks = dict(ready or {})
    check(names(*clocks) and all(type(v) is int and v >= 0 for v in clocks.values()), "queue clocks")
    children = [[] for _ in tasks]
    valid = []
    for i, t in enumerate(tasks):
        check(type(t.value) is str and re.fullmatch("[0-9a-f]{64}", t.value) and t.alternatives
              and type(t.deps) is tuple and all(type(d) is int and 0 <= d < i for d in t.deps),
              "dependency order or output identity")
        for dep in t.deps:
            children[dep].append(i)
        check(all(b.offer.ops and b.offer.ops == t.alternatives[0].offer.ops and
                  len(b.inputs) == len(t.deps) for b in t.alternatives), "inconsistent alternatives")
        choices = Registry.admissible(t.alternatives, limits, lambda b: b.offer, catalog)
        check(choices, "task has no compatible implementation")
        valid.append(choices)
    copies = {}
    moves = tuple(moves)
    check(all(not b.offer.ops and not b.inputs for b in moves), "non-transfer binding")
    for b in Registry.admissible(moves, limits, lambda b: b.offer, catalog):
        o = b.offer
        copies.setdefault((o.boundary, o.source, o.target), []).append(b)

    rank = {}
    for i in reversed(range(len(tasks))):
        rank[i] = (sum(b.offer.ns for b in valid[i]) // len(valid[i])
                   + max((rank[j] for j in children[i]), default=0))
    # Replicas are scoped to this invocation and keyed by producer and view.
    states = [_Placement(0, 0, clocks, {}, (0,) * len(limits.budget), ())]
    for i in sorted(rank, key=lambda j: (-rank[j], j)):
        candidates = [candidate for state in states for choice in valid[i]
                      for candidate in _placements(state, i, choice, tasks, copies, limits.budget)]
        check(candidates, "no placement in beam with measured transfers and capacity")
        states = sorted(candidates, key=lambda state: (state.finish, state.traffic, sum(state.footprint)))[:width]
    best = states[0]
    providers = () if catalog is None else tuple(
        tuple(catalog.binding(r.choice.offer).items()) for r in best.timeline)
    return Schedule(best.timeline, best.footprint, best.finish, providers)
