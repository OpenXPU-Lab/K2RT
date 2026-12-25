# SPDX-License-Identifier: Apache-2.0
"""Host-only binding for a parent-approved callback shape. No execution authority."""
from dataclasses import dataclass
from struct import pack
from .kl1_iq import Comparison, compile_region, place
from .kl1_resident import Workload
from .portfolio import check, digest, pin

_TYPE = {"IQ2_S": 22, "IQ3_XXS": 18}


@dataclass(frozen=True)
class Parent:
    registration: str   # authenticated table, weight spans and operator policy
    layer: int
    rows: int
    experts: int
    epoch: int
    reservation: int
    capacity: int       # incremental bytes available after live-through buffers
    protected: frozenset


def lower(work, comparison, parent, approved):
    """approved is a parent-authenticated set of host descriptor digests.

    A single-expert plan can nominate a shape. It cannot qualify a graph.
    Return None on a policy miss. Invalid inputs or incomplete evidence raise.
    """
    check(type(work) is Workload and type(comparison) is Comparison and type(parent) is Parent,
          "inputs")
    s = comparison.study
    p = s.region
    check(type(approved) is frozenset and all(map(pin, approved)) and pin(parent.registration)
          and type(parent.protected) is frozenset
          and all(type(i) is int and 0 <= i < 2**32 for i in parent.protected),
          "parent policy")
    check(type(parent.layer) is int and 0 <= parent.layer < 2**32
          and all(type(i) is int and 0 < i < 2**64 for i in
                  (parent.rows, parent.experts, parent.epoch, parent.reservation, parent.capacity)),
          "shape")
    if (parent.layer in parent.protected or not 4 <= parent.rows <= 64
            or not 8 <= parent.experts <= 256 or s.kind != "chain"
            or p.role != "expert" or p.rows != 4 or p.sample != "callback"
            or p.formats == ("IQ3_XXS", "IQ2_S")):
        return None
    check(work.pd == 0 and work.shared_reserve >= parent.capacity
          and parent.capacity <= work.limits.budget[0], "capacity")

    def bind(study, recipe):
        check(study == s and recipe == "w4", "unselected shape")
        fields = (parent.layer, parent.rows, parent.experts, *map(_TYPE.get, p.formats),
                  parent.epoch, parent.reservation, parent.capacity)
        key = digest(("iq-host-lease-v1", parent, work, s.key, p.contract, plan.key, recipe))
        # The parent's authorization is separate from the component comparison.
        if key not in approved:
            return None
        return pack("<8Q", *fields) + bytes.fromhex(key)

    plan = compile_region(work, p, comparison, bind)
    placement = place(work, comparison)
    check(len(placement.timeline) == 1 and placement.finish_ns == plan.score_ns
          and placement.timeline[0].choice.offer == plan.offers[0], "placement")
    if plan.recipes != ("w4",) or parent.capacity < s.minimum:
        return None
    result, = plan.invoke()
    return result
