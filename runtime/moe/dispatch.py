"""One MoE layer. The caller supplies an authorized, immutable topology snapshot."""
from dataclasses import dataclass
import math
import re
import struct

IQ = ("IQ1_S", "IQ1_S", "IQ2_XXS")
IQ_BYTES = {"IQ1_S": 50, "IQ1_M": 56, "IQ2_XXS": 66, "IQ2_XS": 74}
IQ_FORMATS = (IQ, ("IQ1_M", "IQ1_M", "IQ2_XXS"), ("IQ2_XXS", "IQ2_XXS", "IQ2_XS"))
I8 = ("I8",) * 3
CPU = "cpu.iq-q8_k"
POOL = "k2rt.pool_compute.fc_i8.v1"
_TILES = {128: 32, 1024: 128}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def f32(x):
    require(type(x) in (int, float) and -3.4028234663852886e38 <= x <= 3.4028234663852886e38,
            "expected finite binary32")
    return struct.unpack("<f", struct.pack("<f", x))[0]


def natural(x):
    return type(x) is int and 0 <= x < 2**63


@dataclass(frozen=True)
class Expert:
    id: int
    digest: str             # SHA-256 of ordered gate, up and down material
    formats: tuple
    hidden: int
    intermediate: int

    @property
    def key(self):
        return (self.id, self.digest, self.formats, self.hidden, self.intermediate)

    @property
    def weight_bytes(self):
        cells = self.hidden * self.intermediate
        if self.formats == I8:
            return cells * 3
        require(self.formats in IQ_FORMATS, "unsupported IQ weights")
        return cells // 256 * sum(IQ_BYTES[t] for t in self.formats)

    @property
    def pinned(self):
        # Three independent W, Xmax and Wmax sets. Match pool_compute's
        # 256-byte guards on each side and 64-byte lease alignment.
        return self.weight_bytes + (3 * (512 + 2 * 576) if self.formats == I8 else 0)

    @property
    def scratch(self):
        if self.formats in IQ_FORMATS:
            # Up to four routed rows share one unpack. One Q8_K row per token.
            return 4 * (4 * (2 * self.hidden + 3 * self.intermediate) +
                        292 * max(self.hidden, self.intermediate) // 256)
        return 5 * _TILES[self.hidden] * self.hidden + 2 * 512 + 576


@dataclass(frozen=True)
class Endpoint:
    card: str
    pd: int | None
    capacity: int
    backend: str
    links: frozenset = frozenset()
    resident: frozenset = frozenset()
    reserved: int = 0
    queued: int = 0
    online: bool = True

    @property
    def key(self):
        return (self.card, self.pd)


@dataclass(frozen=True)
class Item:
    token: int
    slot: int
    expert: int
    score: float


@dataclass(frozen=True)
class Batch:
    owner: tuple
    backend: str
    expert: Expert
    items: tuple
    hit: bool

    @property
    def tiles(self):
        m = _TILES[self.expert.hidden] if self.backend == POOL else 4
        return (len(self.items) + m - 1) // m

    @property
    def fc_calls(self):
        return self.tiles * 3 if self.backend == POOL else 0

    @property
    def weight_h2d(self):
        return self.expert.weight_bytes if self.backend == POOL and not self.hit else 0

    def projections(self):
        """Describe the three native FC stages. Padding rows are excluded from gather."""
        require(self.backend == POOL and self.expert.formats == I8, "no native IQ backend")
        n = self.expert.hidden
        m = _TILES[n]
        for start in range(0, len(self.items), m):
            for stage in ("gate", "up", "down"):
                yield stage, (m, n, n), self.items[start:start+m]


@dataclass(frozen=True)
class Plan:
    batches: tuple
    gather: tuple
    peak: dict

    @property
    def weight_h2d(self):
        return sum(b.weight_h2d for b in self.batches)


def plan(routes, experts, nodes):
    """Group per expert, pin once per PD, reuse scratch serially. No eviction."""
    require(routes and experts and nodes, "empty request")
    catalog = {}
    for e in experts:
        require(natural(e.id) and e.id not in catalog and isinstance(e.digest, str)
                and re.fullmatch("[0-9a-f]{64}", e.digest), "invalid or duplicate expert")
        require(natural(e.hidden) and natural(e.intermediate) and min(e.hidden, e.intermediate) > 0
                and ((e.formats in IQ_FORMATS and e.hidden % 256 == e.intermediate % 256 == 0)
                     or (e.formats == I8 and e.hidden == e.intermediate and e.hidden in _TILES)),
                "unadmitted formats or dimensions")
        catalog[e.id] = e
    require(len({e.hidden for e in experts}) == 1, "incompatible layer widths")
    keys = {e.key: e for e in experts}
    pinned, scratch, queue = {}, {}, {}
    for n in nodes:
        require(isinstance(n.card, str) and n.card.strip() and n.key not in pinned and
                all(natural(x) for x in (n.capacity, n.queued, n.reserved)) and type(n.online) is bool,
                "invalid or duplicate endpoint")
        require((n.backend == CPU and n.pd is None and not n.links) or
                (n.backend == POOL and type(n.pd) is int and n.pd in (0, 1) and
                 n.links <= {"h2d", "d2h"}), "invalid backend, PD or transfer")
        require(isinstance(n.resident, frozenset) and all(k in keys and
                (keys[k].formats in IQ_FORMATS) == (n.backend == CPU) for k in n.resident), "stale residency")
        pinned[n.key] = n.reserved + sum(keys[k].pinned for k in n.resident)
        require(pinned[n.key] <= n.capacity, "resident capacity exceeded")
        scratch[n.key] = 0
        queue[n.key] = n.queued

    grouped, order = {}, []
    for t, row in enumerate(routes):
        require(row and len(row) == len(routes[0]), "invalid top-k")
        seen, slots = set(), []
        for s, (eid, score) in enumerate(row):
            require(natural(eid) and eid in catalog and eid not in seen, "invalid route ID")
            seen.add(eid)
            value = f32(score)
            require(0 <= score <= 1, "invalid probability")
            item = Item(t, s, eid, value)
            grouped.setdefault(eid, []).append(item)
            slots.append(item)
        require(abs(math.fsum(i.score for i in slots) - 1) <= 1e-6, "unnormalized scores")
        order.append(tuple(slots))

    batches = []
    for eid in sorted(grouped, key=lambda i: (-catalog[i].pinned, -len(grouped[i]), i)):
        e = catalog[eid]
        choices = []
        for n in nodes:
            if not n.online or (e.formats in IQ_FORMATS) != (n.backend == CPU):
                continue
            if n.backend == POOL and n.links != {"h2d", "d2h"}:
                continue
            hit = e.key in n.resident
            extra = 0 if hit else e.pinned
            peak = pinned[n.key] + extra + max(scratch[n.key], e.scratch)
            if peak <= n.capacity:
                choices.append(((not hit, queue[n.key], peak / n.capacity, n.key), n, extra))
        require(choices, f"no admitted path or capacity for expert {eid}")
        _, n, extra = min(choices, key=lambda c: c[0])
        pinned[n.key] += extra
        scratch[n.key] = max(scratch[n.key], e.scratch)
        queue[n.key] += len(grouped[eid])
        batches.append(Batch(n.key, n.backend, e, tuple(grouped[eid]), extra == 0))
    return Plan(tuple(batches), tuple(order), {k: v + scratch[k] for k, v in pinned.items()})


def gather(p, completed):
    """Validate owner, expert, count and width. Add in token/slot order with two FP32 roundings."""
    pending = {b.expert.id: b for b in p.batches}
    vectors = {}
    for batch, rows in completed:
        require(pending.pop(batch.expert.id, None) == batch, "duplicate or foreign batch")
        require(len(rows) == len(batch.items), "wrong result count")
        for item, row in zip(batch.items, rows):
            require(len(row) == batch.expert.hidden, "wrong vector width")
            vectors[item] = tuple(map(f32, row))
    require(not pending, "incomplete results")
    out = []
    for slots in p.gather:
        total = [0.] * len(vectors[slots[0]])
        for item in slots:
            for j, value in enumerate(vectors[item]):
                total[j] = f32(total[j] + f32(value * item.score))
        out.append(total)
    return out


def run(p, workers):
    """Each trusted worker is already bound to a physical owner and its backend."""
    require(all(callable(workers.get(b.owner)) for b in p.batches), "missing bound worker")
    return gather(p, ((b, workers[b.owner](b)) for b in p.batches))
