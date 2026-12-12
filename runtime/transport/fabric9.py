"""Pure same-card peer planner for a single batch of settled producer dependencies.

The executor must revalidate the card, driver, allocation leases and route
authorization, wait for both sides' prior users, and retain the leases through
completion. Steps are ordered. Two copies in one step start together and both
must complete before either destination can be exposed or the next step starts.
For a direct step, verify one SSE acknowledgement per copy before exposing data.
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from typing import Literal


PUBLIC_SHA256 = "19f8768b59aade3215cc7e76dc41838eade11ad74e630cdd84fdd9952ec09908"
ALIGNMENT = 4096
Tier = Literal["HBM", "L3"]
Route = Literal["direct", "edma", "host"]
Direction = Literal["01", "10", "duplex"]


@dataclass(frozen=True)
class Identity:
    card: str
    driver: str
    runtime: str

    def __post_init__(self):
        if not all(isinstance(value, str) and value.strip() for value in (self.card, self.driver, self.runtime)):
            raise ValueError("verified card, driver and runtime identity required")


@dataclass(frozen=True)
class Allocation:
    identity: Identity
    pd: int
    tier: Tier
    owner: str
    lease: str
    capacity: int

    def __post_init__(self):
        if (type(self.pd) is not int or self.pd not in (0, 1) or self.tier not in ("HBM", "L3") or
                not self.owner or not self.lease or type(self.capacity) is not int or self.capacity <= 0):
            raise ValueError("valid PD, memory tier and live allocation extent required")


@dataclass(frozen=True)
class Copy:
    source: Allocation
    destination: Allocation
    source_offset: int
    destination_offset: int
    size: int

    def __post_init__(self):
        if self.source.pd == self.destination.pd:
            raise ValueError("peer copy must connect opposite PDs")
        if (type(self.size) is not int or self.size <= 0 or
                any(type(offset) is not int or offset < 0 or offset + self.size > allocation.capacity
                    for allocation, offset in ((self.source, self.source_offset),
                                               (self.destination, self.destination_offset)))):
            raise ValueError("peer copy exceeds an owned allocation")


@dataclass(frozen=True)
class Access:
    """Use verified current settings. The SSE entry can fall back to host EDMA."""
    identity: Identity
    owner: str
    direct_state: Literal["unknown", "disabled", "enabled"] = "unknown"
    allow_host: bool = False
    allow_edma: bool = False
    direct_guarantees_no_edma: bool = False

    def __post_init__(self):
        if not self.owner or self.direct_state not in ("unknown", "disabled", "enabled"):
            raise ValueError("verified owner and explicit direct state required")
        if any(type(value) is not bool for value in
               (self.allow_host, self.allow_edma, self.direct_guarantees_no_edma)):
            raise ValueError("route authorizations must be booleans")


@dataclass(frozen=True)
class Observation:
    """One series measured from first copy-call entry to last return, before readback."""

    series: str
    route: Route
    direction: Direction
    tiers: tuple[Tier, Tier]
    size: int
    channels: int
    workload: str
    critical_ns: tuple[int, ...]

    @property
    def median_ns(self):
        return median(self.critical_ns)


@dataclass(frozen=True)
class Calibration:
    observations: tuple[Observation, ...]
    verified_identity: Identity | None = None

    @classmethod
    def from_public(cls, path: Path, *, verified_identity: Identity | None = None):
        """An unbound file is reference evidence. Binding requires independent local identity reconciliation."""
        raw = Path(path).read_bytes()
        if sha256(raw).hexdigest() != PUBLIC_SHA256:
            raise ValueError("public calibration SHA-256 mismatch")
        windows = json.loads(raw)["fabric"]["windows"]
        observations = []
        for window in windows:
            for case in window["cases"]:
                critical_ns = []
                for calls, direct_acks, readback in case["rounds"]:
                    start = min(call[2] for call in calls)
                    stop = max(call[3] for call in calls)
                    if (not start < stop <= readback or
                            direct_acks != (len(calls) if case["path"] == "direct" else 0)):
                        raise ValueError("invalid transfer completion evidence")
                    critical_ns.append(stop - start)
                observations.append(Observation(window["series"], case["path"], case["direction"],
                                                tuple(window["tiers"]), case["bytes_per_call"], case["channels"],
                                                case["workload"], tuple(critical_ns)))
        return cls(tuple(observations), verified_identity)

    def lookup(self, route: Route, direction: Direction, tiers: tuple[Tier, Tier], size: int,
               *, workload: str = "idle", channels: int = 1) -> Observation | None:
        """Use the exact key. Prefer the most repeated single series, retaining its identity."""
        rows = (row for row in self.observations if (row.route, row.direction, row.tiers, row.size,
                row.workload, row.channels) == (route, direction, tiers, size, workload, channels))
        return min(rows, key=lambda row: (-len(row.critical_ns), row.series), default=None)


@dataclass(frozen=True)
class Step:
    route: Route
    copies: tuple[Copy, ...]
    observation: Observation | None

    @property
    def calibrated(self) -> bool:
        return self.observation is not None

    @property
    def critical_ns(self) -> int | float | None:
        """Median host copy interval. Producer waits and independent readback are outside it."""
        return self.observation.median_ns if self.observation is not None else None

    @property
    def requires_sse_acknowledgements(self) -> int:
        return len(self.copies) if self.route == "direct" else 0


def _merge(copies: tuple[Copy, ...], prefer_combined) -> list[Copy]:
    merged = []
    for copy in copies:
        if merged:
            prior = merged[-1]
            if (prior.source == copy.source and prior.destination == copy.destination and
                    prior.source_offset + prior.size == copy.source_offset and
                    prior.destination_offset + prior.size == copy.destination_offset):
                combined = Copy(prior.source, prior.destination, prior.source_offset,
                                prior.destination_offset, prior.size + copy.size)
                if prefer_combined(prior, copy, combined):
                    merged[-1] = combined
                    continue
        merged.append(copy)
    return merged


def _can_pair(a: Copy, b: Copy) -> bool:
    if (a.source.pd == b.source.pd or a.size != b.size or
            (a.source.tier, a.destination.tier) != (b.source.tier, b.destination.tier)):
        return False
    for source, destination in ((a, b), (b, a)):
        if source.source == destination.destination and (
                source.source_offset < destination.destination_offset + destination.size and
                destination.destination_offset < source.source_offset + source.size):
            return False
    return True


def _candidates(copy: Copy, access: Access) -> tuple[Route, ...]:
    routes = []
    if access.allow_host:
        routes.append("host")
    if copy.size % ALIGNMENT == 0:
        if access.direct_state == "disabled" and access.allow_edma:
            routes.append("edma")
        if (access.direct_state == "enabled" and
                (access.allow_edma or access.direct_guarantees_no_edma)):
            routes.append("direct")
    return tuple(routes)


def plan(copies, access: Access, calibration: Calibration | None = None, *, workload: str = "idle") -> tuple[Step, ...]:
    """Plan an ordered batch with no observers between contiguous copies that may coalesce.

    Leases identify distinct whole allocations within an owner/PD and must not
    alias. Unknown shapes can use an authorized route with no time estimate.
    A local binding and matching active workload are needed before reference
    samples influence a choice. Uncalibrated routes prefer explicit staging
    when authorized, followed by EDMA or direct according to current state.
    """
    copies = tuple(copies)
    allocations = {}
    for copy in copies:
        for endpoint in (copy.source, copy.destination):
            if endpoint.identity != access.identity or endpoint.owner != access.owner:
                raise ValueError("mixed physical card, driver, runtime or owner")
            if allocations.setdefault((endpoint.pd, endpoint.lease), endpoint) != endpoint:
                raise ValueError("inconsistent metadata for one allocation lease")
    if calibration is not None and calibration.verified_identity not in (None, access.identity):
        raise ValueError("calibration belongs to a different verified identity")
    calibrated = calibration is not None and calibration.verified_identity == access.identity

    def choices(group):
        copy = group[0]
        direction = "duplex" if len(group) == 2 else ("01" if copy.source.pd == 0 else "10")
        tiers = (copy.source.tier, copy.destination.tier)
        result = []
        for route in _candidates(copy, access):
            row = calibration.lookup(route, direction, tiers, copy.size, workload=workload) if calibrated else None
            result.append(Step(route, group, row))
        return result

    def fastest(candidates):
        return min(candidates, key=lambda step: step.critical_ns if step.calibrated else float("inf"),
                   default=None)

    def prefer_combined(first, second, combined):
        whole = fastest(choices((combined,)))
        if whole is None:
            return False
        parts = (fastest(choices((first,))), fastest(choices((second,))))
        if any(part is None for part in parts):
            return True
        measured = [part.critical_ns for part in parts if part.calibrated]
        if not whole.calibrated:
            return not measured
        return whole.critical_ns <= sum(measured) if measured else True

    pending = _merge(copies, prefer_combined)
    solo = [fastest(choices((copy,))) for copy in pending]
    if any(step is None for step in solo):
        raise ValueError("no authorized route for one or more copy extents")
    steps = []
    index = 0
    while index < len(solo):
        first = solo[index]
        if index + 1 < len(solo):
            second = solo[index + 1]
            if first.calibrated and second.calibrated and _can_pair(pending[index], pending[index + 1]):
                paired = fastest(choices((pending[index], pending[index + 1])))
                if (paired is not None and paired.calibrated and
                        paired.critical_ns < first.critical_ns + second.critical_ns):
                    steps.append(paired)
                    index += 2
                    continue
        steps.append(first)
        index += 1
    return tuple(steps)
