# SPDX-License-Identifier: Apache-2.0
"""Pack persistent views and reuse transient storage across ordered stages."""
from dataclasses import dataclass
from .commands import View, check_view


@dataclass(frozen=True)
class Stage:
    index: int
    pd: int
    weights: int
    state: int
    scratch: int


@dataclass(frozen=True)
class SerialLayout:
    """One allocation per active domain. Stage completion fences scratch reuse."""
    stages: tuple[Stage, ...]
    required: tuple[int, int]
    scratch: tuple[int, int]

    def bind(self, pools, capacities):
        if self != serial_layout(self.stages, self.required):
            raise ValueError("layout changed")
        if set(pools) != {i for i, size in enumerate(self.required) if size}:
            raise ValueError("domain inventory")
        for pd, view in pools.items():
            if (type(pd) is not int or not isinstance(view, View)
                    or type(view.owner) is not int or view.owner != pd
                    or type(view.allocation) is not int or view.allocation < 1
                    or type(capacities.get((pd, view.allocation))) is not int):
                raise ValueError("invalid owner pool")
            check_view(view, capacities, alignment=256)
            if view.size < self.required[pd]:
                raise ValueError("insufficient owner pool")
        offsets = [0, 0]
        result = {}
        for stage in self.stages:
            pd = stage.pd
            base = pools[pd]
            regions = {}
            for name in ("weights", "state", "scratch"):
                size = getattr(stage, name)
                if not size:
                    continue
                if name == "scratch":
                    start = self.required[pd] - self.scratch[pd]
                else:
                    start = offsets[pd]
                    offsets[pd] += _aligned(size)
                regions[name] = View(pd, base.allocation, base.offset + start, size)
            result[stage.index] = regions
        return result


def _aligned(n):
    return (n + 255) & ~255


def serial_layout(stages, budgets):
    """Budgets are usable spans after code, guards and owner reservations.

    The owner must verify the physical aperture before binding each allocation.
    This planner never infers aliasing or a transfer from data types. Only use
    when every consumer of scratch finishes before the next same-PD stage.
    """
    stages = tuple(stages)
    if (not stages or len(budgets) != 2 or
            any(type(n) is not int or n < 0 for n in budgets)):
        raise ValueError("bad serial inventory")
    seen = set()
    persistent, scratch = [0, 0], [0, 0]
    for s in stages:
        if (type(s) is not Stage or type(s.index) is not int or s.index < 0
                or s.index in seen or type(s.pd) is not int or s.pd not in (0, 1)
                or any(type(n) is not int or n < 0 for n in (s.weights, s.state, s.scratch))
                or not (s.weights or s.state or s.scratch)):
            raise ValueError("bad serial stage")
        seen.add(s.index)
        persistent[s.pd] += _aligned(s.weights) + _aligned(s.state)
        scratch[s.pd] = max(scratch[s.pd], _aligned(s.scratch))
    required = tuple(a + b for a, b in zip(persistent, scratch))
    if any(n > limit or n > 2**32 for n, limit in zip(required, budgets)):
        raise ValueError("PD budget or aperture exceeded")
    return SerialLayout(stages, required, tuple(scratch))
