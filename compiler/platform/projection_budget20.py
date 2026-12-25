# SPDX-License-Identifier: Apache-2.0
"""Select an already compiled W20 graph under a per-domain logical budget."""

from dataclasses import dataclass

from compiler.portfolio import Registry, check
from compiler.v04.graph20 import PD_CAPACITY


@dataclass(frozen=True)
class Candidate:
    mode: str
    graph: object
    resident_bytes: tuple[int, int]
    projection_savings_ns: tuple[int, int]
    fast_pack: bool = False
    pack_savings_ns: tuple[int, int] = (0, 0)

    def record(self):
        return dict(mode=self.mode, providers=self.graph.plan.graph20["providers"], plan_sha256=self.graph.plan.digest,
                    resident_bytes_by_pd=self.resident_bytes,
                    estimated_serial_projection_savings_ns_by_pd=self.projection_savings_ns,
                    fast_pack=self.fast_pack, estimated_serial_pack_savings_ns_by_pd=self.pack_savings_ns)


@dataclass(frozen=True)
class Selection:
    candidate: Candidate
    candidates: tuple[Candidate, ...]
    budget: tuple[int, int]
    image_directory: str | None = None
    pack_ledger_sha256: str | None = None

    def argv(self):
        """Projection mode and budget flags for the same caller inputs and catalog."""
        flags = ("--graph20-mode", self.candidate.mode, "--graph20-budget", *map(str, self.budget))
        if self.candidate.fast_pack:
            flags += ("--graph20-fast-pack",)
        if self.image_directory is not None and (self.candidate.mode != "control" or self.candidate.fast_pack):
            flags += ("--graph20-images", self.image_directory)
        return flags

    def record(self):
        rows = []
        for item in self.candidates:
            row = item.record()
            row["fits"] = all(used <= limit for used, limit in zip(item.resident_bytes, self.budget, strict=True))
            rows.append(row)
        return dict(mode=self.candidate.mode, fast_pack=self.candidate.fast_pack, budget_by_pd=self.budget,
                    argv=self.argv(), candidates=rows, pack_ledger_sha256=self.pack_ledger_sha256,
                    budget_basis="logical guarded native allocations plus resident image registration and caller reservations",
                    ranking_basis="sum of measured component savings over compiled projection and encoder launches")


def select(build, budget, *, build_fast=None):
    """Compare compiled auto variants, then provider ablations if neither fits."""
    budget = tuple(budget)
    if len(budget) != 2 or any(type(limit) is not int or not 0 < limit <= PD_CAPACITY for limit in budget):
        raise ValueError("invalid per-domain graph projection budget")

    def validate(item, mode, fast_pack):
        if (not isinstance(item, Candidate) or item.mode != mode or item.fast_pack is not fast_pack
                or len(item.resident_bytes) != 2 or len(item.projection_savings_ns) != 2 or len(item.pack_savings_ns) != 2
                or any(type(size) is not int or size < 0 for size in item.resident_bytes)
                or any(type(cost) is not int for cost in (*item.projection_savings_ns, *item.pack_savings_ns))
                or (not fast_pack and any(item.pack_savings_ns))):
            raise ValueError("invalid compiled projection candidate")
        return item

    def compile_mode(mode):
        legacy = validate(build(mode), mode, False)
        fast = build_fast(legacy) if build_fast is not None else None
        return (legacy,) if fast is None else (legacy, validate(fast, mode, True))

    def fits(item):
        return all(used <= limit for used, limit in zip(item.resident_bytes, budget, strict=True))

    def admit(item):
        check(fits(item), "per-domain projection budget exceeded")

    def rank(item):
        return (-sum((*item.projection_savings_ns, *item.pack_savings_ns)), max(item.resident_bytes),
                sum(item.resident_bytes), item.fast_pack, item.mode)

    auto = compile_mode("auto")
    # Preserve the original auto-first policy. Ablations are compiled only
    # if every auto layout misses the budget, before any launch.
    if any(map(fits,auto)):
        return Selection(Registry.select(auto,rank,admit,"no auto layout"),auto,budget)
    providers = auto[0].graph.plan.graph20["providers"]
    if len(providers) not in (1, 2) or set(providers) - {"m28", "m1"}:
        raise ValueError("whole auto graph exceeds projection budget and has no feasible ablation")
    modes = ("m28", "m1", "control") if len(providers) == 2 else ("control",)
    alternatives = tuple(item for mode in modes for item in compile_mode(mode))
    report = ", ".join(f"{item.mode}{'+fast' if item.fast_pack else ''}={item.resident_bytes}"
                       for item in (*auto, *alternatives))
    chosen = Registry.select(alternatives,rank,admit,
                             f"no W20 graph fits requested budget {budget} ({report})")
    return Selection(chosen, (*auto, *alternatives), budget)
