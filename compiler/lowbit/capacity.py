# SPDX-License-Identifier: Apache-2.0
"""Byte budgets for independent PD memory pools and logical buffer lifetimes."""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import accumulate, combinations

from .formats import FORMATS, Weight
from .scales import validate_limits


TIERS = ("hbm", "l3")
SCALE_SUBNORMAL_POLICIES = ("preserve", "flush-signed-zero")


def _uint(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")


def _extent(name, pd, tier, begin, end, alignment):
    if type(name) is not str or not name or type(tier) is not str or tier not in TIERS:
        raise ValueError("a named allocation needs an HBM or L3 tier")
    _uint(pd, "PD")
    _uint(begin, "lifetime start")
    _uint(end, "lifetime end", begin + 1)
    _uint(alignment, "alignment", 1)


def _aligned(size, alignment):
    return ((size + alignment - 1) // alignment) * alignment


@dataclass(frozen=True)
class Pool:
    pd: int
    hbm: int
    l3: int

    def __post_init__(self):
        _uint(self.pd, "PD")
        _uint(self.hbm, "HBM budget")
        _uint(self.l3, "L3 budget")


@dataclass(frozen=True)
class Span:
    name: str
    pd: int
    tier: str
    size: int
    begin: int
    end: int
    alignment: int = 1
    allocation: str | None = field(default=None, kw_only=True)

    def __post_init__(self):
        _extent(self.name, self.pd, self.tier, self.begin, self.end, self.alignment)
        _uint(self.size, "allocation size")
        if self.allocation is not None and (type(self.allocation) is not str or not self.allocation.strip()):
            raise ValueError("shared allocation requires an explicit identity")


@dataclass(frozen=True)
class Budget:
    """The same HBM/L3 inventory and lifetime accounting for all region offers."""

    pools: tuple[Pool, ...]
    state: tuple[Span, ...] = ()

    def __post_init__(self):
        if type(self.pools) is not tuple or not self.pools or type(self.state) is not tuple:
            raise ValueError("budget requires pool and state tuples")
        self.footprint()

    @property
    def limits(self) -> tuple[int, ...]:
        return tuple(getattr(pool, tier) for pool in self.pools for tier in TIERS)

    def footprint(self, *spans: Span) -> tuple[int, ...]:
        return peak(self.pools, (*self.state, *spans))

    def fits(self, usage: tuple[int, ...]) -> bool:
        limits = self.limits
        if type(usage) is not tuple or len(usage) != len(limits):
            raise ValueError("usage must contain HBM and L3 bytes for each pool")
        for size in usage:
            _uint(size, "pool usage")
        return all(size <= cap for size, cap in zip(usage, limits, strict=True))


@dataclass(frozen=True)
class Shard:
    pd: int
    n0: int
    rows: int
    k0: int
    cols: int

    def __post_init__(self):
        _uint(self.pd, "PD")
        _uint(self.n0, "first row")
        _uint(self.rows, "rows", 1)
        _uint(self.k0, "first column")
        _uint(self.cols, "columns", 1)


@dataclass(frozen=True)
class PanelLayout:
    """Physical panel components and their byte counts per source GGUF block.

    Scale limits are absolute FP16 words in the source block's field order.
    The subnormal requirement independently constrains the arithmetic contract.
    """

    name: str
    format: str
    components: tuple[tuple[str, int], ...]
    scale_limits: tuple[int, ...] | None = field(default=None, kw_only=True)
    required_scale_subnormals: str | None = field(default=None, kw_only=True)

    def __post_init__(self):
        if type(self.name) is not str or not self.name.strip():
            raise ValueError("panel layout requires a name")
        if type(self.format) is not str or self.format not in FORMATS:
            raise ValueError("panel layout requires a known GGUF format")
        if self.scale_limits is not None:
            validate_limits(self.format, self.scale_limits)
        policy = self.required_scale_subnormals
        if policy is not None and (type(policy) is not str or policy not in SCALE_SUBNORMAL_POLICIES):
            raise ValueError("unknown panel scale subnormal handling")
        if type(self.components) is not tuple or not self.components:
            raise ValueError("panel layout requires physical components")
        names = set()
        for component in self.components:
            if type(component) is not tuple or len(component) != 2:
                raise ValueError("physical component must be a (name, bytes) tuple")
            name, size = component
            if type(name) is not str or not name.strip() or name in names:
                raise ValueError("physical components require distinct nonempty names")
            _uint(size, "component bytes per block", 1)
            names.add(name)


def _overlap(a, b):
    return (a.n0 < b.n0 + b.rows and b.n0 < a.n0 + a.rows
            and a.k0 < b.k0 + b.cols and b.k0 < a.k0 + a.cols)


def resident(weight: Weight, shards: Iterable[Shard], begin: int, end: int,
             alignment: int = 1) -> tuple[Span, ...]:
    """Account for a full partition of the compressed weight across PDs."""
    if not isinstance(weight, Weight) or not isinstance(shards, Iterable):
        raise ValueError("weight and shard iterable required")
    shards = tuple(shards)
    spans = []
    for s in shards:
        if not isinstance(s, Shard):
            raise ValueError("expected a weight shard")
        _, row_bytes = next(weight.tile(s.n0, s.rows, s.k0, s.cols))
        name = f"{weight.name}[{s.n0}:{s.n0 + s.rows},{s.k0}:{s.k0 + s.cols}]"
        spans.append(Span(name, s.pd, "hbm", s.rows * row_bytes, begin, end, alignment))
    if any(_overlap(a, b) for a, b in combinations(shards, 2)):
        raise ValueError("weight shards overlap")
    # Disjoint in-bounds rectangles with equal total area cover every element.
    if sum(shard.rows * shard.cols for shard in shards) != weight.n * weight.k:
        raise ValueError("weight shards leave holes")
    return tuple(spans)


def panel_resident(weight: Weight, shards: Iterable[Shard], begin: int, end: int,
                   alignment: int = 1, *, layout: PanelLayout) -> tuple[Span, ...]:
    """Charge each panel component independently across the full weight partition."""
    if not isinstance(weight, Weight) or not isinstance(layout, PanelLayout) or layout.format != weight.format:
        raise ValueError("panel layout must match the source weight format")
    originals = resident(weight, shards, begin, end, alignment)
    block_bytes = weight.layout.block_bytes
    return tuple(
        Span(f"{span.name}.{layout.name}.{name}", span.pd, "hbm",
             (span.size // block_bytes) * size, begin, end, alignment)
        for span in originals for name, size in layout.components
    )


def paged_kv(name: str, pd: int, *, tokens: int, page_tokens: int,
             k_token_bytes: int, v_token_bytes: int, metadata_page_bytes: int,
             begin: int, end: int, alignment: int = 1, tier: str = "hbm") -> tuple[Span, ...]:
    """Reserve full physical K, V and metadata pages for this lifetime.

    Per-token byte counts include all heads assigned to this PD. Each plane's
    page is aligned independently, including the final partially filled page.
    """
    _extent(name, pd, tier, begin, end, alignment)
    _uint(tokens, "tokens")
    _uint(page_tokens, "page tokens", 1)
    _uint(k_token_bytes, "K bytes per token", 1)
    _uint(v_token_bytes, "V bytes per token", 1)
    _uint(metadata_page_bytes, "metadata bytes per page")
    pages = (tokens + page_tokens - 1) // page_tokens
    plane_bytes = (("k", page_tokens * k_token_bytes), ("v", page_tokens * v_token_bytes),
                   ("metadata", metadata_page_bytes))
    return tuple(Span(f"{name}.{part}", pd, tier, pages * _aligned(size, alignment), begin, end, alignment)
                 for part, size in plane_bytes if pages and size)


def peak(pools: Iterable[Pool], spans: Iterable[Span]) -> tuple[int, ...]:
    """Return HBM/L3 peak bytes in pool order, including any budget overage.

    Each allocation contributes its aligned size over [begin, end). Spans with
    an explicit shared allocation identity count once while any use is active.
    Identity is local to a PD and tier. Display names never imply aliasing.
    """
    if not isinstance(pools, Iterable) or not isinstance(spans, Iterable):
        raise ValueError("pool and span iterables required")
    events = {}
    for pool in pools:
        if not isinstance(pool, Pool) or (pool.pd, "hbm") in events:
            raise ValueError("pools must describe distinct PDs")
        for tier in TIERS:
            events[pool.pd, tier] = defaultdict(int)
    shared = {}

    def charge(timeline, begin, end, amount):
        timeline[begin] += amount
        timeline[end] -= amount

    for span in spans:
        if not isinstance(span, Span) or (span.pd, span.tier) not in events:
            raise ValueError("allocation requires a declared PD pool")
        if span.allocation is None:
            charge(events[span.pd, span.tier], span.begin, span.end, _aligned(span.size, span.alignment))
            continue
        extent = (span.size, span.alignment)
        previous, intervals = shared.setdefault((span.pd, span.tier, span.allocation), (extent, []))
        if previous != extent:
            raise ValueError("shared allocation extents must agree")
        intervals.append((span.begin, span.end))

    for (pd, tier, _), ((size, alignment), intervals) in shared.items():
        timeline = events[pd, tier]
        amount = _aligned(size, alignment)
        ordered = sorted(intervals)
        begin, end = ordered[0]
        for next_begin, next_end in ordered[1:]:
            if next_begin > end:
                charge(timeline, begin, end, amount)
                begin = next_begin
            end = max(end, next_end)
        charge(timeline, begin, end, amount)
    return tuple(max(accumulate(timeline[t] for t in sorted(timeline)), default=0)
                 for timeline in events.values())
