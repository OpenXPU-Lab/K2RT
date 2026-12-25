# SPDX-License-Identifier: Apache-2.0
"""Evidence-keyed provider selection. No implicit casts, transfers or host kernels.

An offer consumes a contiguous region (possibly a whole fork/join graph).
Its peak includes resident state, input, output, scratch and live-through
allocations in every physical pool. Sequential regions share a boundary
view, never an assumption of shared addresses. Represent a conversion,
migration or repack as an explicit zero-op offer with a measured cost.
"""
from dataclasses import asdict, dataclass, is_dataclass
import hashlib
import json
import re
from statistics import median_high


def digest(obj):
    def encode(x):
        if is_dataclass(x):
            return asdict(x)
        if isinstance(x, frozenset):
            return sorted(x)
        raise TypeError(type(x))
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False, default=encode).encode()).hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def names(*items):
    return all(type(v) is str and v.strip() for v in items)


def vector(xs, minimum=0):
    return type(xs) is tuple and xs and all(type(v) is int and v >= minimum for v in xs)


def pin(x):
    return type(x) is str and re.fullmatch("[a-f0-9]{64}", x)


@dataclass(frozen=True)
class Op:
    kind: str
    shape: tuple
    dtype: str
    semantic_sha256: str

    def __post_init__(self):
        check(names(self.kind, self.dtype) and vector(self.shape, 1) and
              pin(self.semantic_sha256), "operation descriptor")


@dataclass(frozen=True)
class View:
    layout: str
    placement: str

    def __post_init__(self):
        check(names(self.layout, self.placement), "storage representation")


@dataclass(frozen=True)
class Limits:
    hardware: str
    capabilities: frozenset
    contracts: frozenset
    budget: tuple
    requests: int = 1

    def __post_init__(self):
        check(type(self.capabilities) is frozenset and type(self.contracts) is frozenset and
              self.contracts and names(self.hardware, *self.capabilities, *self.contracts)
              and vector(self.budget) and type(self.requests) is int and self.requests > 0, "limits")


@dataclass(frozen=True)
class Offer:
    recipe: str
    ops: tuple
    source: View
    target: View
    hardware: str
    requires: frozenset
    contract: str
    peak: tuple
    samples_ns: tuple
    proof: str
    setup_ns: int = 0
    # Zero-op edges are scoped to the logical boundary value. The caller
    # supplies its digest explicitly, so equal layouts cannot alias shapes.
    boundary: str = ""

    def __post_init__(self):
        check(type(self.ops) is tuple and all(isinstance(op, Op) for op in self.ops) and
              isinstance(self.source, View) and isinstance(self.target, View) and
              (self.ops and not self.boundary or not self.ops and self.source != self.target
               and pin(self.boundary)), "region or explicit movement")
        check(type(self.requires) is frozenset and names(self.recipe, self.hardware, self.contract,
              *self.requires) and pin(self.proof) and vector(self.peak)
              and vector(self.samples_ns, 1) and type(self.setup_ns) is int and self.setup_ns >= 0,
              "provider evidence")

    def fits(self, limits):
        return (self.hardware == limits.hardware and self.requires <= limits.capabilities
                and self.contract in limits.contracts and len(self.peak) == len(limits.budget)
                and all(a <= b for a, b in zip(self.peak, limits.budget)))

    @property
    def ns(self):
        # Integer upper median, including submission, completion and any
        # internal communication. Never add those charges a second time.
        return median_high(self.samples_ns)


@dataclass(frozen=True)
class Plan:
    offers: tuple
    callbacks: tuple
    score_ns: int
    key: str
    providers: tuple = ()

    @property
    def recipes(self):
        return tuple(o.recipe for o in self.offers)

    def invoke(self):
        return tuple(lower() for lower in self.callbacks)

    def record(self):
        doc = dict(key=self.key, score_ns=self.score_ns, recipes=list(self.recipes),
                   proofs=[o.proof for o in self.offers], selections=[digest(o) for o in self.offers])
        if len(self.offers) == 1:
            doc["recipe"] = self.recipes[0]
        if self.providers:
            doc["providers"] = [dict(row) for row in self.providers]
        return dict(doc, decision_sha256=digest(doc))


class Registry:
    def __init__(self):
        self._items = {}

    def register(self, offer, lower):
        self.register_many(((offer, lower),))

    def register_many(self, bindings):
        """Validate a family completely before publishing any of its offers."""
        pending = {}
        for offer, lower in bindings:
            check(isinstance(offer, Offer) and callable(lower), "provider binding")
            key = digest(offer)
            check(key not in self._items and key not in pending, "duplicate calibration")
            pending[key] = (offer, lower)
        self._items.update(pending)

    @staticmethod
    def admissible(items, limits, offer, catalog=None):
        """Share admission across the region planner and the DAG scheduler."""
        if catalog is not None:
            # Legacy framework packages install portfolio.py alone.
            from .registry import Catalog
            check(type(catalog) is Catalog and catalog.limits == limits, "catalog scope")
        return [item for item in items if offer(item).fits(limits)
                and (catalog is None or catalog.allows(offer(item)))]

    @staticmethod
    def select(items, priority, validate, error):
        """Select a single legal edge before any lowering or submission.

        Priority is scoped to its caller. Legacy kernel priorities are never
        interpreted as calibrated samples. Never retry a lowering callback.
        """
        # An unpriced inventory cannot break a tie. Require the owner to
        # resolve ambiguous implementations before an uncalibrated nomination.
        selected = []
        for item in items if priority is None else sorted(items, key=priority):
            try:
                validate(item)
            except ValueError:
                continue
            if priority is not None:
                return item
            check(not selected, "ambiguous unpriced implementations")
            selected.append(item)
        check(selected, error)
        return selected[0]

    def choose(self, ops, source, target, limits, *, boundaries=(), catalog=None):
        """Exact shortest path over position and representation, with positive edge costs."""
        from heapq import heappush, heappop
        from itertools import count
        check(type(ops) is tuple and ops and all(isinstance(o, Op) for o in ops)
              and isinstance(source, View) and isinstance(target, View) and isinstance(limits, Limits)
              and (not boundaries or len(boundaries) == len(ops)+1 and all(map(pin, boundaries))),
              "workload")
        def plan(path, cost):
            entries = [self._items[k] for k in path]
            offers = tuple(e[0] for e in entries)
            keys = self._items if catalog is None else (k for k,_ in admitted)
            identity = [ops, source, target, limits, boundaries, sorted(keys)]
            providers = ()
            if catalog is not None:
                identity.append(catalog.approved)
                providers = tuple(tuple(catalog.binding(o).items()) for o in offers)
            return Plan(offers, tuple(e[1] for e in entries), cost, digest(identity), providers)

        def price(o):
            return o.setup_ns + o.ns * limits.requests

        admitted = self.admissible(self._items.items(), limits, lambda kv: kv[1][0], catalog)
        # With no boundary identities the sole operation has no legal copy edges.
        if len(ops) == 1 and not boundaries:
            direct = ((key, o) for key, (o, _) in admitted if o.source == source
                      and o.target == target and o.ops == ops)
            key, selected = self.select(direct, lambda x: (price(x[1]), x[0]), lambda _: None,
                                        "no calibrated route satisfying the requested contract")
            return plan((key,), price(selected))
        index = {}
        for key, (offer, _) in sorted(admitted):
            index.setdefault(offer.source, []).append((key, offer))
        serial = count()
        queue = [(0, next(serial), 0, source, None, ())]
        done = set()
        while queue:
            cost, _, pos, view, contract, path = heappop(queue)
            if (pos, view, contract) in done:
                continue
            done.add((pos, view, contract))
            if pos == len(ops) and view == target:
                return plan(path, cost)
            for key, item in index.get(view, ()):
                # Permission to compare full-program contracts does not imply
                # permission to splice their unvalidated intermediate values.
                if contract is not None and item.contract != contract:
                    continue
                end = pos + len(item.ops)
                if item.ops != ops[pos:end] or (not item.ops and
                        (not boundaries or boundaries[pos] != item.boundary)):
                    continue
                heappush(queue, (cost + price(item),
                                 next(serial), end, item.target, item.contract, path + (key,)))
        raise ValueError("no calibrated route satisfying the requested contract")
