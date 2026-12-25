"""Capacity planning and submission for a typed chain's physical byte spans."""
from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from time import monotonic_ns

if __package__:
    from .resident_queue import AmbiguousCompletion,OwnerLanes
else:
    from resident_queue import AmbiguousCompletion,OwnerLanes

ALIGNMENT = 64


def _count(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError("invalid nonnegative byte or time count")


def _extent(size):
    return -(-size // ALIGNMENT) * ALIGNMENT


@dataclass(frozen=True)
class DomainBudget:
    capacity: int
    reserved: int = 0
    ready_ns: int = 0
    healthy: bool = True

    def __post_init__(self):
        _count(self.capacity, 1)
        _count(self.reserved)
        _count(self.ready_ns)
        if self.reserved > self.capacity or type(self.healthy) is not bool:
            raise ValueError("invalid physical domain budget")


@dataclass(frozen=True)
class Stage:
    name: str
    output_bytes: int
    weight_bytes: int = 0
    state_bytes: int = 0
    scratch_bytes: int = 0
    compute_ns: int = 1

    def __post_init__(self):
        if type(self.name) is not str or not self.name:
            raise ValueError("stage identity required")
        _count(self.output_bytes, 1)
        _count(self.compute_ns, 1)
        for size in (self.weight_bytes, self.state_bytes, self.scratch_bytes):
            _count(size)


@dataclass(frozen=True)
class HostLink:
    staging_bytes: int
    d2h_bytes_per_second: int
    h2d_bytes_per_second: int
    chunk_overhead_ns: int = 0

    def __post_init__(self):
        _count(self.staging_bytes, 1)
        _count(self.d2h_bytes_per_second, 1)
        _count(self.h2d_bytes_per_second, 1)
        _count(self.chunk_overhead_ns)

    def cost_ns(self, size):
        full, tail = divmod(size, self.staging_bytes)

        def cost(chunk):
            return self.chunk_overhead_ns + sum(
                -(-chunk * 10**9 // rate)
                for rate in (self.d2h_bytes_per_second, self.h2d_bytes_per_second)
            )

        return full * cost(self.staging_bytes) + (cost(tail) if tail else 0)


@dataclass(frozen=True)
class HostIO:
    h2d_bytes_per_second: int
    d2h_bytes_per_second: int
    copy_overhead_ns: int = 0

    def __post_init__(self):
        _count(self.h2d_bytes_per_second, 1)
        _count(self.d2h_bytes_per_second, 1)
        _count(self.copy_overhead_ns)

    def upload_ns(self, size):
        return self.copy_overhead_ns - (-size * 10**9 // self.h2d_bytes_per_second)

    def download_ns(self, size):
        return self.copy_overhead_ns - (-size * 10**9 // self.d2h_bytes_per_second)


@dataclass(frozen=True)
class Handoff:
    before_stage: int
    source: int
    destination: int
    payload_bytes: int
    chunks: int
    estimated_ns: int
    route: str = "host-staged"


@dataclass(frozen=True)
class HostIOEstimate:
    weight_h2d_ns: tuple[int, int]
    input_h2d_ns: int
    output_d2h_ns: int


@dataclass(frozen=True)
class ChainPlan:
    domains: tuple[int, ...]
    peak_bytes: tuple[int, int]
    new_weight_bytes: tuple[int, int]
    state_bytes: tuple[int, int]
    handoffs: tuple[Handoff, ...]
    estimated_completion_ns: int
    host_io_estimate: HostIOEstimate | None


def plan_chain(domains, stages, input_bytes, *, host_link=None, host_io=None, resident=None, pins=None):
    """Choose a local chain or one contiguous cut, including both PD orientations."""
    domains, stages = tuple(domains), tuple(stages)
    if len(domains) != 2 or not all(isinstance(d, DomainBudget) for d in domains):
        raise ValueError("exactly two independent PD budgets required")
    if not stages or not all(isinstance(s, Stage) for s in stages):
        raise ValueError("nonempty chain of Stage objects required")
    _count(input_bytes, 1)
    weights = {stage.name: stage.weight_bytes for stage in stages}
    if len(weights) != len(stages):
        raise ValueError("duplicate stage identity")
    if host_link is not None and not isinstance(host_link, HostLink):
        raise ValueError("expected an explicit host-staged link")
    if host_io is not None and not isinstance(host_io, HostIO):
        raise ValueError("expected an explicit ingress and egress cost model")
    resident = ({}, {}) if resident is None else tuple(resident)
    if len(resident) != 2:
        raise ValueError("resident names and byte sizes required for each PD")
    for entries in resident:
        for name, size in entries.items():
            _count(size, 1)
            if name in weights and weights[name] != size:
                raise ValueError(f"resident weight size changed for {name}")
    pins = {} if pins is None else dict(pins)
    if pins.keys() - weights.keys() or any(type(pd) is not int or pd not in (0, 1) for pd in pins.values()):
        raise ValueError("invalid stage affinity")

    baseline = [
        domain.reserved + sum(_extent(n) for n in entries.values())
        for domain, entries in zip(domains, resident, strict=True)
    ]
    if any(n > domain.capacity for n, domain in zip(baseline, domains, strict=True)):
        raise MemoryError("existing residency exceeds a PD budget")
    assignments = [(pd,) * len(stages) for pd in (0, 1)]
    if host_link is not None:
        assignments.extend(
            (pd,) * cut + (1 - pd,) * (len(stages) - cut)
            for cut in range(1, len(stages)) for pd in (0, 1)
        )

    def candidate(assignment):
        if any(not domains[pd].healthy or pins.get(stage.name, pd) != pd
               for pd, stage in zip(assignment, stages, strict=True)):
            return None
        new = [0, 0]
        state = [0, 0]
        weight_h2d_ns = [0, 0]
        finish = 0
        permanent = baseline.copy()
        for pd, stage in zip(assignment, stages, strict=True):
            if stage.weight_bytes and stage.name not in resident[pd]:
                new[pd] += stage.weight_bytes
                permanent[pd] += _extent(stage.weight_bytes)
                if host_io is not None:
                    cost = host_io.upload_ns(stage.weight_bytes)
                    weight_h2d_ns[pd] += cost
                    finish = max(finish, domains[pd].ready_ns) + cost
            state[pd] += _extent(stage.state_bytes)
        permanent = [used + extra for used, extra in zip(permanent, state, strict=True)]
        peak = permanent.copy()
        handoffs = []
        previous_pd, span = assignment[0], input_bytes
        io = None
        if host_io is not None:
            io = HostIOEstimate(tuple(weight_h2d_ns), host_io.upload_ns(input_bytes),
                                host_io.download_ns(stages[-1].output_bytes))
            finish = max(finish, domains[previous_pd].ready_ns) + io.input_h2d_ns
        for index, (pd, stage) in enumerate(zip(assignment, stages, strict=True)):
            finish = max(finish, domains[pd].ready_ns)
            if pd != previous_pd:
                chunks = -(-span // host_link.staging_bytes)
                cost = host_link.cost_ns(span)
                handoffs.append(Handoff(index, previous_pd, pd, span, chunks, cost))
                finish += cost
            current = permanent[pd] + _extent(span) + _extent(stage.output_bytes) + _extent(stage.scratch_bytes)
            peak[pd] = max(peak[pd], current)
            finish += stage.compute_ns
            previous_pd, span = pd, stage.output_bytes
        if any(n > domain.capacity for n, domain in zip(peak, domains, strict=True)):
            return None
        if io is not None:
            finish += io.output_d2h_ns
        return ChainPlan(assignment, tuple(peak), tuple(new), tuple(state), tuple(handoffs), finish, io)

    def preference(plan):
        occupancy = max(
            Fraction(n, domain.capacity) for n, domain in zip(plan.peak_bytes, domains, strict=True)
        )
        return (
            plan.estimated_completion_ns,
            sum(2 * move.payload_bytes for move in plan.handoffs),
            sum(plan.new_weight_bytes),
            occupancy,
            plan.domains,
        )

    admitted = (plan for assignment in assignments if (plan := candidate(assignment)) is not None)
    chosen = min(admitted, key=preference, default=None)
    if chosen is None:
        route = "with the host-staged link" if host_link is not None else "without an admitted cross-PD link"
        raise MemoryError(f"chain does not fit independently owned healthy PD budgets {route}")
    return chosen


class ChainQueue:
    """Run a single activation chain using synchronous owner-lane operations.

    Factory lanes expose describe, allocate, write, read, clear, execute, free,
    and close. Operations return after the corresponding lane has settled.
    AmbiguousCompletion quarantines that lane's remaining bytes.
    """

    def __init__(self, domains, create, *, backend, host_link=None, host_io=None):
        self.domains = tuple(domains)
        if len(self.domains) != 2 or not all(isinstance(d, DomainBudget) for d in self.domains):
            raise ValueError("exactly two independent PD budgets required")
        if type(backend) is not str or not backend:
            raise ValueError("explicit execution backend required")
        if host_link is not None and not isinstance(host_link, HostLink):
            raise ValueError("expected an explicit host-staged link")
        if host_io is not None and not isinstance(host_io, HostIO):
            raise ValueError("expected an explicit ingress and egress cost model")
        self.backend = backend
        self.host_link = host_link
        self.host_io = host_io
        self._resident = ({}, {})
        self._quarantined = set()
        self._held_transients = []
        if not any(budget.healthy for budget in self.domains):
            raise MemoryError("no healthy PD owner")
        self._owners = OwnerLanes((pd for pd, budget in enumerate(self.domains) if budget.healthy), create)
        try:
            identities = set()
            for pd, _, _ in self._owners.owners:
                reported_backend, reported_pd, identity = self._owners.call(pd, "describe")
                if (reported_backend != backend or type(reported_pd) is not int or reported_pd != pd
                        or type(identity) is not str or not identity or identity in identities):
                    raise ValueError("unexpected execution backend or shared PD identity")
                identities.add(identity)
        except BaseException as exc:
            try:
                self.close()
            except BaseException as cleanup:
                raise exc from cleanup
            raise

    def run(self, stages, activation, weights, *, pins=None):
        """Take immutable host inputs. A completed call returns bytes and its receipt."""
        with self._owners.gate:
            self._owners.check_open()
            stages = tuple(stages)
            if not stages or not all(isinstance(stage, Stage) for stage in stages):
                raise ValueError("nonempty chain of Stage objects required")
            if type(activation) is not bytes:
                raise ValueError("activation requires immutable bytes")
            sizes = {stage.name: stage.weight_bytes for stage in stages if stage.weight_bytes}
            weights = dict(weights)
            if weights.keys() != sizes.keys() or any(
                type(data) is not bytes or len(data) != sizes[name] for name, data in weights.items()
            ):
                raise ValueError("incomplete or incorrect weight bytes")
            digests = {name: sha256(data).digest() for name, data in weights.items()}
            for entries in self._resident:
                if any(name in digests and digests[name] != digest
                       for name, (_, _, digest) in entries.items()):
                    raise ValueError("resident key cannot be rebound to different weights")
            residency = tuple({name: size for name, (_, size, _) in entries.items()}
                              for entries in self._resident)
            plan = plan_chain(self.domains, stages, len(activation), host_link=self.host_link,
                              host_io=self.host_io, resident=residency, pins=pins)
            return self._execute(stages, activation, weights, digests, plan)

    def _execute(self, stages, activation, weights, digests, plan):
        active = []
        receipt = dict(backend=self.backend, h2d_bytes=[0, 0], d2h_bytes=[0, 0],
                       handoff_chunks=0, peak_host_staging_bytes=0, stages_completed=0,
                       begin_ns=monotonic_ns())

        def call(pd, method, *args):
            try:
                return self._owners.call(pd, method, *args)
            except AmbiguousCompletion:
                self._quarantined.add(pd)
                raise

        def allocate(pd, size):
            buffer = call(pd, "allocate", size)
            active.append((pd, buffer))
            return buffer

        def release(pd, buffer):
            try:
                call(pd, "free", buffer)
            except BaseException:
                # A failing release may already have consumed the handle.
                self._quarantined.add(pd)
                raise
            active.remove((pd, buffer))

        def write(pd, buffer, offset, data):
            call(pd, "write", buffer, offset, data)
            receipt["h2d_bytes"][pd] += len(data)

        def read(pd, buffer, offset, size):
            data = call(pd, "read", buffer, offset, size)
            if type(data) is not bytes or len(data) != size:
                raise ValueError("lane did not return the requested span")
            receipt["d2h_bytes"][pd] += size
            return data

        def execute():
            states = {}
            for pd, stage in zip(plan.domains, stages, strict=True):
                if stage.weight_bytes and stage.name not in self._resident[pd]:
                    buffer = allocate(pd, stage.weight_bytes)
                    write(pd, buffer, 0, weights[stage.name])
                    self._resident[pd][stage.name] = (buffer, stage.weight_bytes, digests[stage.name])
                    active.remove((pd, buffer))
                if stage.state_bytes:
                    states[stage.name] = allocate(pd, stage.state_bytes)
                    call(pd, "clear", states[stage.name])

            prior_pd, span = plan.domains[0], len(activation)
            prior = allocate(prior_pd, span)
            write(prior_pd, prior, 0, activation)
            for pd, stage in zip(plan.domains, stages, strict=True):
                if pd != prior_pd:
                    incoming = allocate(pd, span)
                    limit = self.host_link.staging_bytes
                    for offset in range(0, span, limit):
                        data = read(prior_pd, prior, offset, min(limit, span - offset))
                        write(pd, incoming, offset, data)
                        receipt["handoff_chunks"] += 1
                        receipt["peak_host_staging_bytes"] = max(receipt["peak_host_staging_bytes"], len(data))
                        del data
                    release(prior_pd, prior)
                    prior = incoming
                output = allocate(pd, stage.output_bytes)
                scratch = allocate(pd, stage.scratch_bytes) if stage.scratch_bytes else None
                weight = self._resident[pd][stage.name][0] if stage.weight_bytes else None
                call(pd, "execute", stage, prior, weight, states.get(stage.name), scratch, output)
                receipt["stages_completed"] += 1
                if scratch is not None:
                    release(pd, scratch)
                release(pd, prior)
                prior_pd, prior, span = pd, output, stage.output_bytes
            return read(prior_pd, prior, 0, span)

        def cleanup():
            errors = []
            for pd, buffer in reversed(active.copy()):
                if pd not in self._quarantined:
                    try:
                        release(pd, buffer)
                    except BaseException as exc:
                        self._quarantined.add(pd)
                        errors.append(exc)
            if errors:
                raise RuntimeError("graph transient reclamation failed") from errors[0]

        try:
            try:
                result = execute()
            except BaseException as exc:
                try:
                    cleanup()
                except BaseException as cleanup_error:
                    raise exc from cleanup_error
                raise
            cleanup()
        except BaseException:
            self._owners.failed = True
            self._held_transients.extend(active)
            raise
        receipt["end_ns"] = monotonic_ns()
        return result, plan, receipt

    @property
    def quarantined_domains(self):
        with self._owners.gate:
            return tuple(sorted(self._quarantined))

    def recover(self,pd):
        with self._owners.gate:
            self._owners.recover(pd)
            self._resident[pd].clear()
            self._held_transients=[item for item in self._held_transients if item[0]!=pd]
            self._quarantined.discard(pd)

    def close(self):
        with self._owners.gate:
            try:
                self._owners.close(self._quarantined)
            finally:
                self._quarantined.update(self._owners.quarantined)
                for pd, entries in enumerate(self._resident):
                    if pd not in self._quarantined:
                        entries.clear()
