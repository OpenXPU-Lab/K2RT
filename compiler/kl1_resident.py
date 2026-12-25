# SPDX-License-Identifier: Apache-2.0
"""Compile a *nomination* for a set of tensor shapes sharing a physical cache.

The same packed B serves all measured prompt widths. A panel requested at
two widths is allocated and prepared once. Costs below are predictions for
the calibrated projections, never end-to-end measurements or authority to
launch. The framework supplies a physical (deduplicated) model inventory.
"""
from dataclasses import dataclass, replace
from .kl1_dense import Measurement
from .ir.panels import geometry
from .portfolio import Limits, Registry, check, digest, pin, vector


@dataclass(frozen=True)
class Trial:
    sample: Measurement
    # Consecutive K-by-N panels of the expanded signed byte view.
    panel_bytes: tuple
    path: str
    structure: str

    @property
    def mask(self):
        return sum(1 << i for i, code in enumerate(self.path) if code != "o")

    def validate(self):
        check(type(self.sample) is Measurement and pin(self.structure), "missing calibration")
        offer = self.sample.offer()
        p = self.sample.projection
        check(p.arithmetic == "v7-dual-a8", "non-prefill contract")
        parts = geometry([p.k,p.n,p.m])
        check(vector(self.panel_bytes,1) and self.panel_bytes == tuple(
              count*64*p.k for _,count in parts), "unqualified panel split")
        check(type(self.path) is str and len(self.path) == len(self.panel_bytes)
              and set(self.path) <= set("osd"), "illegal data movement")
        recipe = {"d": "direct", "s": "stage", "o": "online"}.get(self.path[0])
        if len(set(self.path)) > 1:
            recipe = self.path
        check(self.sample.recipe == recipe, "placement and evidence differ")
        return offer


@dataclass(frozen=True)
class Family:
    # Shape-scoped provider settings also affect other weights of the same
    # shape. Charge every matching allocation, including weights skipped by
    # the current execution trace.
    k: int
    n: int
    distinct: int
    # (logical row count, actual calls of this shape per request)
    calls: tuple
    trials: tuple

    def __post_init__(self):
        check(vector((self.k, self.n, self.distinct), 1)
              and type(self.calls) is tuple and self.calls and all(
                  vector(c, 1) and len(c) == 2 for c in self.calls)
              and 1 <= len(self.calls) <= 4 and len({c[0] for c in self.calls}) == len(self.calls)
              and self.calls == tuple(sorted(self.calls)), "model inventory")
        check(type(self.trials) is tuple and self.trials and all(type(t) is Trial for t in self.trials),
              "trial set")


@dataclass(frozen=True)
class Workload:
    model: str
    inventory: str
    backend: str
    limits: Limits
    # Bytes available for incremental placement, after base model, KV,
    # temporary space and safety margin have all been charged externally.
    extra_budget: int
    shared_reserve: int
    pd: int = 0

    def __post_init__(self):
        check(all(pin(s) for s in (self.model, self.inventory, self.backend)), "model/owner identity")
        check(type(self.pd) is int and self.pd in (0, 1) and type(self.limits) is Limits
              and len(self.limits.budget) == 2 and self.backend in self.limits.capabilities
              and f"pd{self.pd}" in self.limits.capabilities, "domain constraints")
        check(vector((self.extra_budget, self.shared_reserve)) and self.shared_reserve > 0
              and self.extra_budget <= self.limits.budget[self.pd], "incremental budget")


@dataclass(frozen=True)
class Selection:
    k: int
    n: int
    distinct: int
    mask: int
    extra_per_weight: int
    setup_ns: int
    execution_ns: int
    # M, matched calls in one request, method, per-panel path, proof
    uses: tuple


@dataclass(frozen=True)
class Nomination:
    inputs: str
    selections: tuple
    estimated_ns: int
    extra_bytes: int

    @property
    def key(self):
        return digest(self)

    def settings(self):
        terms = []
        for s in self.selections:
            for m, _, route, _, _ in s.uses:
                if route != "online":
                    terms.append(f"{s.k}x{s.n}x{m}:{route}")
        check(len(terms) <= 24, "Common Q4 descriptor limit")
        return {"KUNLUN_HPC55_EVO": ",".join(terms)} if terms else {}


def _placements(f, w, seen):
    choices = {m: {} for m, _ in f.calls}
    projections, setup = {}, {}
    layout = f.trials[0].panel_bytes
    for trial in f.trials:
        o = trial.validate()
        r, mask = trial.sample, trial.mask
        p = r.projection
        check((p.k, p.n) == (f.k, f.n) and p.m in choices and trial.panel_bytes == layout,
              "unrelated panel or width")
        check(r.artifact == w.backend and r.pd == w.pd and o.fits(w.limits), "incompatible calibration")
        check(projections.setdefault(p.m, p) == p and f.trials[0].sample.projection.weight == p.weight,
              "width uses a different anchor")
        check(not seen.intersection(r.receipts), "reused observation")
        seen.update(r.receipts)
        by_recipe = choices[p.m]
        check(r.recipe not in by_recipe, "merge repeated measurements before selection")
        by_recipe[r.recipe] = (o.ns, mask, trial.path, digest(trial))
        # Use an observed setup envelope at this exact union mask. An
        # unmeasured union is not granted a discount or silently extrapolated.
        setup[mask] = max(setup.get(mask, 0), o.setup_ns)
    # Best schedule for each possible union of panels. At most four live
    # states for two panels, irrespective of how many widths were combined.
    partial = {0: (0, ())}
    for m, count in f.calls:
        check("online" in choices[m], "missing online control")
        advanced = {}
        for prev, (cost, used) in partial.items():
            for recipe, (hot, mask, path, proof) in choices[m].items():
                option = (cost + hot * count * w.limits.requests,
                          used + ((m, count, recipe, path, proof),))
                key = prev | mask
                if key not in advanced or option < advanced[key]:
                    advanced[key] = option
        partial = advanced
    for mask, (cost, used) in sorted(partial.items()):
        if mask in setup:
            extra = sum(n for i, n in enumerate(layout) if mask & (1 << i))
            yield Selection(f.k, f.n, f.distinct, mask, extra, setup[mask]*f.distinct, cost, used)


def nominate(workload, families):
    """Compose measured choices with a Pareto frontier over shared HBM.

    The extra pool is in bytes. Unknown projections are executed unchanged
    by the caller outside this opt-in selection.
    """
    check(type(workload) is Workload and type(families) is tuple and families
          and all(type(f) is Family for f in families), "expected model families")
    families = tuple(sorted(families, key=lambda f: (f.k, f.n)))
    check(len({(f.k, f.n) for f in families}) == len(families)
          and sum(len(f.calls) for f in families) <= 24, "duplicate family or oversized table")
    seen = set()
    states = {0: (0, ())}
    for family in families:
        possible = {}
        for sel in _placements(family, workload, seen):
            for space, (cost, selected) in states.items():
                extra = sel.distinct * sel.extra_per_weight
                total = space + extra + (workload.shared_reserve if not space and extra else 0)
                if total > workload.extra_budget:
                    continue
                value = cost + sel.execution_ns + sel.setup_ns
                if total not in possible or value < possible[total][0]:
                    possible[total] = (value, selected + (sel,))
        states, best = {}, None
        for space, option in sorted(possible.items()):
            if best is None or option[0] < best:
                states[space] = option
                best = option[0]
    # One complete placement is the unit of selection. Ranking individual
    # projections independently would charge shared panel setup more than once.
    extra, (cost, choices) = Registry.select(
        states.items(), lambda pair: (pair[1][0],pair[0]),
        lambda pair: check(pair[0]<=workload.extra_budget and len(pair[1][1])==len(families),
                           "partial or over-budget placement"),
        "no compatible measured graph cover")
    canonical = tuple(replace(f, trials=tuple(sorted(f.trials, key=digest))) for f in families)
    return Nomination(digest((workload, canonical)), choices, cost, extra)
