# SPDX-License-Identifier: Apache-2.0
"""Review one measured dispatch family before handing a default to the owner.

The independent reviewer checks provenance, numerics, timing endpoints and
completeness of the comparison. Its approval covers all candidates together.
This module neither runs the selected implementation nor approves a catalog.
"""
from compiler.portfolio import Limits, Registry, check, digest, names, pin
from compiler.registry import Provider, manifest


def comparison(providers, limits, profile):
    """Return the exact document for review. No silent removal of invalid arms."""
    check(type(providers) is tuple and len(providers) >= 2
          and all(type(p) is Provider and p.offer.ops for p in providers)
          and type(limits) is Limits and len(limits.contracts)==1 and names(profile),
          "expected a measured family")
    # record() rechecks eligibility including peak budget, installed capabilities
    # and, where supplied, the original inventory and typed native input.
    rows = [p.record(limits,profile) for p in providers]
    check(len({(r["dispatch_key"],r["evidence_level"]) for r in rows})==1,
          "different workload, placement or evidence level")
    check(len({r["impl_id"] for r in rows})==len(rows)
          and len({r["proof"] for r in rows})==len(rows)
          and len({r["offer"] for r in rows})==len(rows), "duplicate implementation or proof")
    return dict(schema="k2rt-comparison-v1",candidates=sorted(rows,key=lambda r:r["impl_id"]))


def propose(providers, limits, profile, *, reviewed):
    """Select via the production cost model, returning an unsigned proposal."""
    doc = comparison(providers,limits,profile)
    check(pin(reviewed) and digest(doc)==reviewed, "unreviewed comparison")
    owner = providers[0].offer
    registry = Registry()
    registry.register_many((p.offer,lambda p=p: p) for p in providers)
    plan = registry.choose(owner.ops,owner.source,owner.target,limits)
    winner, = plan.invoke()
    defaults = manifest((winner,),limits,profile)
    return winner, dict(reviewed=reviewed, decision=plan.record(), proposed=defaults, deploy=False)
