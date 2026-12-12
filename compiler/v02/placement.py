"""DAG partitioning and a costed host-staged cross-domain dataflow plan."""
from collections import defaultdict
from dataclasses import asdict, dataclass
from fractions import Fraction
from types import MappingProxyType

from compiler.v01.graph import require
from runtime.scheduler.chain import DomainBudget, HostIO, HostLink

from .compiler import Plan, assign_slots, extent


HOST = -1


@dataclass(frozen=True)
class Move:
    before: int
    root: str
    source: int
    destination: int
    size: int
    kind: str


@dataclass(frozen=True)
class Placement:
    plan_identity: str
    domains: tuple[int, ...]
    peak_bytes: tuple[int, int]
    weights: tuple
    weights_bytes: tuple[int, int]
    slots: tuple
    slot_bytes: tuple
    lifetimes: MappingProxyType
    moves: tuple[Move, ...]
    cold_h2d: tuple[int, int]
    warm_h2d: tuple[int, int]
    d2h: tuple[int, int]
    estimated_cold_ns: int
    estimated_warm_ns: int
    fallback_dispatches: int
    cross_domain_payload_bytes: int
    reserved_bytes: tuple[int, int]
    staging_limit_bytes: int | None

    def report(self):
        return {"plan_identity": self.plan_identity, "domains": self.domains, "peak_budget_bytes": self.peak_bytes,
                "resident_weight_span_bytes": self.weights_bytes, "reserved_bytes": self.reserved_bytes,
                "slot_bytes": self.slot_bytes, "cold_h2d_bytes": self.cold_h2d, "warm_h2d_bytes": self.warm_h2d,
                "d2h_bytes": self.d2h, "cross_domain_payload_bytes": self.cross_domain_payload_bytes,
                "fallback_dispatches": self.fallback_dispatches, "staging_limit_bytes": self.staging_limit_bytes,
                "estimated_cold_ns": self.estimated_cold_ns, "estimated_warm_ns": self.estimated_warm_ns,
                "weights": [dict(weights) for weights in self.weights], "moves": [asdict(m) for m in self.moves],
                "lifetimes": [{root: life for (pd, root), life in self.lifetimes.items() if pd == d} for d in (0, 1, HOST)]}


def _validate(plan, budgets, host_link, host_io, dispatch_ns, allow_cpu_fallback):
    require(isinstance(plan, Plan) and len(budgets) == 2 and all(isinstance(d, DomainBudget) for d in budgets),
            "compiled graph and two independent domain budgets required")
    require(host_link is None or isinstance(host_link, HostLink), "invalid inter-domain cost model")
    require(host_io is None or isinstance(host_io, HostIO), "invalid host ingress and egress cost model")
    require(type(dispatch_ns) is int and dispatch_ns >= 0 and type(allow_cpu_fallback) is bool,
            "invalid dispatch cost or fallback policy")


def _build(plan, budgets, domains, *, host_link, host_io, dispatch_ns):
    final = len(plan.commands)
    lives = {}
    origins = {}
    resident = ({}, {})
    moves = []
    fallback = 0

    def need(pd, name, i):
        root = plan.root(name)
        size = plan.tensors[root].span_bytes
        target = (pd, root)
        if target in lives:
            lives[target][1] = i
            return True
        if root in plan.graph.constants:
            if pd != HOST and size:
                resident[pd][root] = plan.graph.constants[root].identity
            return True
        source = origins.get(root, HOST)
        if pd == source:
            return True
        if size and source != HOST and pd != HOST and host_link is None:
            return False
        if size:
            kind = "host-staged" if source != HOST and pd != HOST else ("upload" if source == HOST else "download")
            moves.append(Move(i, root, source, pd, size, kind))
        lives[target] = [i, i]
        if (source, root) in lives:
            lives[source, root][1] = i
        return True

    for i, (command, pd) in enumerate(zip(plan.commands, domains, strict=True)):
        if pd == HOST:
            if "cpu" not in command.routes:
                return None
            fallback += 1
        elif not budgets[pd].healthy or "mock" not in command.routes:
            return None
        for value in command.inputs:
            if not need(pd, value, i):
                return None
        for value in command.outputs:
            origins[value] = pd
            lives[pd, value] = [i, i]
    for out in plan.outputs:
        need(HOST, out, final)

    slots, widths = zip(*(assign_slots({name: life for (pd, name), life in lives.items() if pd == lane},
                                       lambda name: plan.tensors[name].span_bytes) for lane in (0, 1, HOST)), strict=True)
    unique = tuple({key: plan.tensors[root].span_bytes for root, key in weights.items()} for weights in resident)
    weights_bytes = tuple(sum(weights.values()) for weights in unique)
    peaks = tuple(d.reserved + sum(map(extent, unique[pd].values())) + sum(widths[pd]) for pd, d in enumerate(budgets))
    if any(peak > d.capacity for peak, d in zip(peaks, budgets)):
        return None

    h2d, d2h, cross = [0, 0], [0, 0], 0
    at = defaultdict(list)
    for m in moves:
        at[m.before].append(m)
        if m.destination != HOST:
            h2d[m.destination] += m.size
        if m.source != HOST:
            d2h[m.source] += m.size
        if m.kind == "host-staged":
            cross += m.size

    def estimate(cold):
        ns = 0
        if cold and host_io:
            for pd, weights in enumerate(unique):
                if weights:
                    ns = max(ns, budgets[pd].ready_ns)
                    ns += sum(host_io.upload_ns(size) for size in weights.values())
        for i in range(final + 1):
            for m in at[i]:
                if m.kind == "host-staged":
                    ns = max(ns, budgets[m.destination].ready_ns) + host_link.cost_ns(m.size)
                elif m.kind == "upload" and host_io:
                    ns = max(ns, budgets[m.destination].ready_ns) + host_io.upload_ns(m.size)
                elif m.kind == "download" and host_io:
                    ns += host_io.download_ns(m.size)
            if i < final:
                if domains[i] != HOST:
                    ns = max(ns, budgets[domains[i]].ready_ns)
                ns += dispatch_ns
        return ns

    return Placement(plan.identity, domains, peaks, tuple(MappingProxyType(v) for v in resident), weights_bytes,
                     slots, widths, MappingProxyType({k: tuple(v) for k, v in lives.items()}), tuple(moves),
                     tuple(w + b for w, b in zip(h2d, weights_bytes)), tuple(h2d), tuple(d2h), estimate(True), estimate(False),
                     fallback, cross, tuple(b.reserved for b in budgets), host_link.staging_bytes if host_link else None)


def placement_options(plan, budgets, *, placement="auto", host_link=None, host_io=None, cut_candidates=None,
                      dispatch_ns=1, allow_cpu_fallback=False, prefer_warm=True):
    """Compare both single domains and admitted single-cut assignments, with explicit host fallback."""
    budgets = tuple(budgets)
    _validate(plan, budgets, host_link, host_io, dispatch_ns, allow_cpu_fallback)
    require(type(prefer_warm) is bool, "invalid placement temperature preference")
    count = len(plan.commands)
    if placement == "auto":
        subsets = range(1, count) if cut_candidates is None else tuple(cut_candidates)
        require(all(type(cut) is int and 0 < cut < count for cut in subsets), "invalid partition cut")
        requested = [(0,) * count, (1,) * count]
        if host_link is not None:
            requested.extend((pd,) * cut + (1 - pd,) * (count - cut) for cut in subsets for pd in (0, 1))
        if allow_cpu_fallback:
            requested.append((HOST,) * count)
            requested.extend(tuple(pd if "mock" in command.routes and budgets[pd].healthy else HOST
                                   for pd, command in zip(assignment, plan.commands, strict=True))
                             for assignment in tuple(requested) if HOST not in assignment)
    else:
        if type(placement) is int:
            require(placement in (0, 1, HOST), "invalid domain identifier")
            requested = [(placement,) * count]
        else:
            require(isinstance(placement, (tuple, list)), "placement must be auto, a domain, or an explicit assignment")
            requested = [tuple(placement)]
        values = requested[0]
        require(len(values) == count and all(type(d) is int and d in (0, 1, HOST) for d in values), "invalid assignment")
        require((placement != HOST and HOST not in values) or allow_cpu_fallback, "host fallback requires explicit admission")

    def order(p):
        estimated = p.estimated_warm_ns if prefer_warm else p.estimated_cold_ns
        occupancy = max(Fraction(n, b.capacity) for n, b in zip(p.peak_bytes, budgets))
        return (p.fallback_dispatches, estimated, p.cross_domain_payload_bytes, sum(p.weights_bytes), occupancy, p.domains)

    options = (_build(plan, budgets, a, host_link=host_link, host_io=host_io, dispatch_ns=dispatch_ns)
               for a in dict.fromkeys(requested))
    return tuple(sorted((candidate for candidate in options if candidate is not None), key=order))


def plan_placement(plan, budgets, **kwargs):
    options = placement_options(plan, budgets, **kwargs)
    if not options:
        raise MemoryError("no admitted graph placement fits the independently owned budgets and routes")
    return options[0]
