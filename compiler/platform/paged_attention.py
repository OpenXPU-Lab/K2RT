# SPDX-License-Identifier: Apache-2.0
"""Resident views and transfers for one typed paged attention request."""
from dataclasses import dataclass
from struct import unpack_from

from compiler.portfolio import check
from compiler.v04 import attention20 as attn
from compiler.v04.commands import View
from runtime.native import Native
from tensor.kl1_hpc_split.guarded import GUARD, poison_body, read_guarded


@dataclass(frozen=True)
class Resident:
    native: Native
    request: attn.Request
    body: tuple[View, ...]
    guarded: tuple[View, ...]

    @staticmethod
    def storage(pd, request, *, first_slot=0, arms=None):
        check(type(pd) is int and pd in (0, 1) and type(first_slot) is int and first_slot >= 0, "attention allocation owner or slot")
        choices = request.arms if arms is None else arms
        scratch = max(request.scratch_bytes(arm) for arm in choices)
        spans = (*request.shape.spans[:-1], scratch, request.shape.spans[-1])
        guarded = tuple(View(pd, n, 0, size + 2 * len(GUARD)) for n, size in enumerate(spans, first_slot))
        views = tuple(View(v.owner, v.allocation, len(GUARD), size) for v, size in zip(guarded, spans, strict=True))
        return views, guarded

    @classmethod
    def allocate(cls, native, pd, request, *, budget, first_slot=0, arms=None):
        views, guarded = cls.storage(pd, request, first_slot=first_slot, arms=arms)
        check(not any((view.owner, view.allocation) in native.extents for view in guarded), "attention slot already allocated")
        existing = sum(size for (owner, _), size in native.extents.items() if owner == pd)
        check(type(budget) is int and existing + sum(view.size for view in guarded) <= budget, "attention allocation budget")
        for view, region in zip(views, guarded, strict=True):
            native.allocate(view.owner, view.allocation, region.size)
            native.upload(region, GUARD + b"\xa5" * view.size + GUARD)
        return cls(native, request, views, guarded)

    def upload(self, payloads):
        check(tuple(map(len, payloads)) == self.request.shape.spans[:-1], "attention input extents")
        prefixes = unpack_from(f"<{self.request.shape.queries}I", payloads[-1])
        check(prefixes == self.request.visible, "attention metadata prefix differs from the selected workload")
        for view, raw in zip(self.body[:4], payloads, strict=True):
            self.native.upload(view, raw)

    def poison(self):
        for view in self.guarded[4:]:
            poison_body(self.native, view)

    def output(self, prepared):
        self.native.execute(prepared.commands)
        return read_guarded(self.native, self.guarded[-1])
