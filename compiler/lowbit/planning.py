# SPDX-License-Identifier: Apache-2.0
"""Offline low-bit Portfolio adapter. No dispatch, weight conversion or implicit copies."""

from dataclasses import dataclass, field
from functools import cached_property

from compiler.portfolio import Limits, Offer, Op, Registry, View, check, digest, names, pin, vector

from .binding import Binding, check_bindings
from .capacity import Budget, Pool, Shard, Span, panel_resident, resident
from .provider import DESCRIPTOR_ONLY_FORMATS, Layer, Provider


@dataclass(frozen=True)
class Workload:
    """Serialized matmul chain. One step per layer, with all weights kept resident."""

    layers: tuple[Layer, ...]
    pools: tuple[Pool, ...]
    hardware: str
    capabilities: frozenset[str]
    source_pd: int
    target_pd: int
    state: tuple[Span, ...] = ()  # KV, graph-live buffers, and persistent tables
    alignment: int = 64

    def __post_init__(self):
        check(type(self.layers) is tuple and self.layers and all(type(x) is Layer for x in self.layers)
              and type(self.pools) is tuple and self.pools and all(type(x) is Pool for x in self.pools)
              and type(self.state) is tuple and all(type(x) is Span for x in self.state)
              and type(self.capabilities) is frozenset and names(self.hardware, *self.capabilities)
              and type(self.alignment) is int and self.alignment > 0, "invalid low-bit workload")
        domains = {p.pd for p in self.pools}
        check(all(type(pd) is int and pd in domains for pd in (self.source_pd, self.target_pd)),
              "unknown endpoint")
        for a, b in zip(self.layers, self.layers[1:]):
            check((a.m, a.weight.n, a.precision.output) == (b.m, b.weight.k, b.precision.source),
                  "incompatible activation boundary")
        check(all(s.begin < len(self.layers) and s.alignment % self.alignment == 0
                  for s in self.state), "state lifetime or alignment")
        self.budget  # validate PD membership independently of offers

    @cached_property
    def profile(self):
        # Budgets filter existing prices. They do not change the timed operation.
        layouts = {l.weight.format: l.weight.layout for l in self.layers}
        return digest(("k2rt.lowbit.v2", self.layers, layouts, self.hardware, self.capabilities,
                       tuple(p.pd for p in self.pools), self.source_pd, self.target_pd,
                       self.state, self.alignment))

    @cached_property
    def reservations(self):
        sources = {}
        allocated = set()
        spans = list(self.state)
        for layer in self.layers:
            weight = layer.weight
            identity = (weight, layer.shards)
            check(sources.setdefault(weight.name, identity) == identity, "inconsistent resident weight identity")
            layouts = (None, layer.panel) if layer.keep_raw else (layer.panel,)
            for layout in layouts:
                key = (weight.name, layout)
                if key in allocated:
                    continue
                allocated.add(key)
                args = (weight, layer.shards, 0, len(self.layers), self.alignment)
                if layout is None:
                    spans.extend(resident(*args))
                else:
                    spans.extend(panel_resident(*args, layout=layout))
        return tuple(spans)

    @cached_property
    def budget(self):
        return Budget(self.pools, self.reservations)

    @property
    def ops(self):
        return tuple(Op("gguf.matmul", (layer.m, layer.weight.n, layer.weight.k),
                        layer.precision.output, digest((i, layer)))
                     for i, layer in enumerate(self.layers))


@dataclass(frozen=True)
class KReduction:
    """A serial left fold of full-N partials in increasing logical K order."""

    rule: str
    partial: str
    target_pd: int
    shard_order: tuple[int, ...]

    def __post_init__(self):
        check(names(self.rule) and self.rule != "none" and type(self.partial) is str
              and self.partial in ("f16", "bf16", "f32", "i32")
              and vector((self.target_pd,)) and vector(self.shard_order) and len(self.shard_order) >= 2
              and len(set(self.shard_order)) == len(self.shard_order), "invalid ordered K reduction")


@dataclass(frozen=True)
class Placement:
    """The logical projection partition and its materialized working buffers."""

    split: str
    shards: tuple[Shard, ...]  # ordered by logical N or K, independent of PD number
    working: tuple[Span, ...]
    k_reduction: KReduction | None


@dataclass(frozen=True)
class Candidate:
    """One complete region including activation preparation, transport and final wait.

    scratch is incremental to dense I/O, materialized transfers, K partials and
    persistent state. Include transient tiles, tables, activation codes and any
    extra conversion/transport workspace. The reduction contract specifies the K partial dtype.
    """

    index: int
    provider: Provider
    source_pd: int
    target_pd: int
    scratch: tuple[Span, ...]
    transport: str = "local"
    reduction: str = "none"
    k_reduction: KReduction | None = field(default=None, kw_only=True)

    def __post_init__(self):
        check(type(self.provider) is Provider and vector((self.index, self.source_pd, self.target_pd))
              and type(self.scratch) is tuple and names(self.transport, self.reduction),
              "invalid low-bit recipe")
        check(all(type(s) is Span and (s.begin, s.end) == (self.index, self.index + 1)
                  for s in self.scratch), "scratch must cover exactly one serialized step")
        check(self.k_reduction is None or type(self.k_reduction) is KReduction, "invalid ordered K reduction")

    def key(self, work):
        # Bind the complete physical plan, including weight/activation encoding,
        # shard placement, image, conversion policy, scale order and buffer lifetimes.
        return digest((work.profile, self))

    def placement(self, work):
        check(self.index < len(work.layers), "layer index")
        layer = work.layers[self.index]
        check((self.provider.format, self.provider.precision) == (layer.weight.format, layer.precision),
              "weight format or numerical contract mismatch")
        check(self.provider.panel == layer.panel, "resident panel layout mismatch")
        participants = {s.pd for s in layer.shards} | {self.source_pd, self.target_pd}
        check((len(participants) == 1) == (self.transport == "local"), "explicit movement required")
        check((layer.split == "k") == (self.reduction != "none")
              and self.reduction == layer.precision.reduction, "K split needs an exact reduction contract")
        check((layer.split == "k") == (layer.precision.partial != "none"), "K partial dtype required")
        check(all(s.pd in participants and s.alignment % work.alignment == 0
                  for s in self.scratch), "scratch placement or alignment")
        shards = tuple(sorted(layer.shards, key=lambda shard: (shard.n0, shard.k0)))
        ordered = (KReduction(self.reduction, layer.precision.partial, self.target_pd,
                              tuple(shard.pd for shard in shards)) if layer.split == "k" else None)
        check(self.k_reduction is None or self.k_reduction == ordered, "K reduction order, target or dtype mismatch")
        sizes = {"f16": 2, "bf16": 2, "f32": 4, "i32": 4}
        x, y = sizes[layer.precision.source], sizes[layer.precision.output]

        def buffer(name, pd, row_bytes):
            return Span(name, pd, "hbm", layer.m * row_bytes, self.index,
                        self.index + 1, work.alignment)

        io = [buffer("input", self.source_pd, layer.weight.k * x),
              buffer("output", self.target_pd, layer.weight.n * y)]
        for shard in shards:
            # No remote dereference or in-place reduction is assumed. A split
            # input can be a strided view on the source, dense on a remote PD.
            if shard.pd != self.source_pd:
                io.append(buffer("input-copy", shard.pd, shard.cols * x))
            if layer.split == "k":
                width = shard.rows * sizes[layer.precision.partial]
                io.append(buffer("partial", shard.pd, width))
                if shard.pd != self.target_pd:
                    io.append(buffer("received-partial", self.target_pd, width))
            elif shard.pd != self.target_pd:
                io.append(buffer("output-shard", shard.pd, shard.rows * y))
        return Placement(layer.split, shards, tuple(io) + self.scratch, ordered)

    def footprint(self, work):
        return work.budget.footprint(*self.placement(work).working)


@dataclass(frozen=True)
class Quote:
    """Only complete region samples, never isolated dot-product timings."""

    key: str
    samples_ns: tuple[int, ...]
    setup_ns: int = 0
    receipt: str | None = None

    def __post_init__(self):
        check(pin(self.key) and vector(self.samples_ns, 1) and type(self.setup_ns) is int
              and self.setup_ns >= 0 and (self.receipt is None or pin(self.receipt)), "invalid quote")


@dataclass(frozen=True)
class Selection:
    mode: str
    regions: tuple[Candidate, ...]
    score_ns: int
    peak_bytes: tuple[int, ...]
    decision: str
    bindings: tuple[Binding, ...]


def _view(dtype, pd):
    return View("dense.row." + dtype, f"hbm.pd{pd}")


def select(work, entries, *, reviewed=None, requests=1, resident_bindings=()):
    """Return descriptors only. None selects simulation; never mix the two price sources.

    For recorded timings an independent reviewer must approve the digest of each
    entire Quote (including timing samples and receipt), not just its image ID.
    No verifier, approved prices or launch callbacks are installed here.
    """
    check(type(work) is Workload and (reviewed is None or
          type(reviewed) is frozenset and all(pin(x) for x in reviewed)), "review policy")
    simulated = reviewed is None
    contract = digest(tuple(layer.precision for layer in work.layers))
    limits = Limits(work.hardware, work.capabilities, frozenset({contract}), work.budget.limits, requests)
    ops = work.ops
    registry = Registry()
    regions = {}
    image_sets = {}
    check_bindings((), resident=resident_bindings)
    occupied = {(b.owner, b.entry.symbol): b for b in resident_bindings}
    seen = set()
    for candidate, quote in entries:
        check(type(candidate) is Candidate and type(quote) is Quote
              and quote.key == candidate.key(work) and quote.key not in seen,
              "duplicate or stale cost key")
        check((quote.receipt is None) == simulated and (simulated or digest(quote) in reviewed),
              "unreviewed or mixed timing sources")
        seen.add(quote.key)
        placement = candidate.placement(work)
        p = candidate.provider
        if not simulated:
            check(p.format not in DESCRIPTOR_ONLY_FORMATS, "descriptor-only format has no reviewed route")
            check(placement.k_reduction is None or candidate.k_reduction == placement.k_reduction,
                  "reviewed K split requires an explicit ordered reduction")
        usage = work.budget.footprint(*placement.working)
        if not p.covers_input(work.layers[candidate.index]):
            continue
        check(p.entry is not None or (simulated and not resident_bindings),
              "explicit image entry required for replay or resident comparison")
        image_sets[quote.key] = (() if p.entry is None else tuple(
            Binding(shard.pd, p.entry, p.upload_sha256)
            for shard in work.layers[candidate.index].shards))
        if any(occupied.get((b.owner, b.entry.symbol), b) != b for b in image_sets[quote.key]):
            continue  # A cheaper quote cannot replace a resident handle.
        required = p.requires
        if candidate.transport != "local":
            required = required | {"transport." + candidate.transport}
        if candidate.reduction != "none":
            required = required | {"reduce." + candidate.reduction}
        offer = Offer(quote.key, (ops[candidate.index],),
                      _view(p.precision.source, candidate.source_pd),
                      _view(p.precision.output, candidate.target_pd),
                      work.hardware, required, contract, usage, quote.samples_ns,
                      digest(quote), quote.setup_ns)
        registry.register(offer, lambda c=candidate: c)
        regions[quote.key] = candidate
    best = registry.choose(ops, _view(work.layers[0].precision.source, work.source_pd),
                           _view(work.layers[-1].precision.output, work.target_pd), limits)
    # Do not expose a selected plan that aliases a handle on any owner.
    # Alternative prices may coexist in memory, but images cannot share a
    # runtime namespace unless the full binding identities agree.
    bindings = tuple(dict.fromkeys(b for k in best.recipes for b in image_sets[k]))
    check_bindings(bindings, resident=resident_bindings)
    return Selection("simulation" if simulated else "reviewed-replay",
                     tuple(regions[k] for k in best.recipes), best.score_ns,
                     tuple(map(max, zip(*(o.peak for o in best.offers)))),
                     digest((best.key, resident_bindings, bindings)), bindings)
