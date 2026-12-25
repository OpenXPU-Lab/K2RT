# SPDX-License-Identifier: Apache-2.0
"""Whole-request selection over admitted implementations of the same graph.

The owner supplies reviewed observations and a freshly compiled command
identity per implementation. A different input length may reuse a measured
prefix only if every submitted command and resident footprint still match.
History can rank an already admitted plan, never authorize a launch.
"""

from dataclasses import dataclass

from compiler.portfolio import Limits, Offer, Op, Registry, View, check, digest, pin


@dataclass(frozen=True)
class Route:
    name: str
    commands: tuple
    resident: tuple
    capabilities: frozenset
    bind: object


@dataclass(frozen=True)
class History:
    semantics: str
    stack: str
    contract: str
    commands: tuple
    resident: tuple
    ready_ns: tuple
    receipt: str


def choose(routes, history, *, semantics, stack, contract, capabilities, budget, calls, catalog=None):
    """Minimize median request-start to final ready time, including communication."""
    check(pin(semantics) and pin(stack) and type(calls) is int and calls > 0, "graph key")
    limits = Limits(stack, capabilities, frozenset([contract]), budget)
    view = View("resident", "logical-device")
    op = Op("graph.prefix", (calls,), "typed-graph", semantics)
    registry = Registry()
    seen = set()
    history = tuple(history)
    for route in routes:
        check(route.name not in seen and callable(route.bind) and len(route.commands) == calls and
              all(pin(k) for k in route.commands), "ambiguous or incomplete candidate")
        seen.add(route.name)
        samples, proofs = [], []
        for record in history:
            if (record.stack, record.contract, record.semantics, record.commands[:calls], record.resident) != (
                    stack, contract, semantics, route.commands, route.resident):
                continue
            check(pin(record.receipt) and record.receipt not in proofs and record.ready_ns, "receipt identity")
            proofs.append(record.receipt)
            for row in record.ready_ns:
                check(len(row) == len(record.commands) and all(type(t) is int and t > 0 for t in row) and
                      all(a < b for a, b in zip(row, row[1:])), "non-monotonic completion history")
                samples.append(row[calls-1])
        if samples:
            choice = Offer(route.name, (op,), view, view, stack, route.capabilities, contract,
                           route.resident, tuple(samples), digest([proofs, route.commands]))
            registry.register(choice, route.bind)
    return registry.choose((op,), view, view, limits, catalog=catalog)
