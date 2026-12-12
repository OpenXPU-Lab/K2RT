"""Independent HBM domains with resident arenas and staged migration budgets."""
from dataclasses import dataclass

ALIGNMENT = 64


def _aligned(value: int, minimum: int) -> int:
    if type(value) is not int or value < minimum or value % ALIGNMENT:
        raise ValueError("unaligned byte count")
    return value


def _domain(value: int) -> int:
    if type(value) is not int or value not in (0, 1):
        raise ValueError("unknown HBM domain")
    return value


@dataclass(frozen=True)
class Domain:
    capacity: int
    fixed: int
    reserve: int

    def __post_init__(self):
        _aligned(self.capacity, ALIGNMENT)
        _aligned(self.fixed, 0)
        _aligned(self.reserve, 0)
        if self.fixed + self.reserve > self.capacity:
            raise ValueError("fixed/reserved bytes exceed local capacity")


@dataclass(frozen=True)
class Arena:
    name: str
    domain: int
    size: int

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("missing arena identity")
        _domain(self.domain)
        _aligned(self.size, ALIGNMENT)


@dataclass(frozen=True)
class Layout:
    domains: tuple[Domain, Domain]
    arenas: tuple[Arena, ...]

    def __post_init__(self):
        if type(self.domains) is not tuple or len(self.domains) != 2 or not all(
            isinstance(d, Domain) for d in self.domains
        ):
            raise ValueError("expected two HBM domains")
        if type(self.arenas) is not tuple or not all(isinstance(a, Arena) for a in self.arenas):
            raise ValueError("expected an immutable arena list")
        if len({a.name for a in self.arenas}) != len(self.arenas):
            raise ValueError("duplicate arena")
        if min(self.free) < 0:
            raise ValueError("arenas exceed local capacity")

    @property
    def resident(self) -> tuple[int, int]:
        return tuple(sum(a.size for a in self.arenas if a.domain == i) for i in (0, 1))

    @property
    def free(self) -> tuple[int, int]:
        return tuple(d.capacity - d.fixed - d.reserve - n for d, n in zip(
            self.domains, self.resident, strict=True
        ))

    def stage(self, destinations: dict[str, int], host_staging: int) -> "Migration":
        """Reserve all destinations before movement. Publish only after success.

        The owner must quiesce the source generation before reading, copy each
        arena in bounded host-staged chunks, and verify completion before
        publishing the replacement. Unknown completion keeps both allocations
        reserved. No physical addresses or peer access are implied.
        """
        _aligned(host_staging, ALIGNMENT)
        known = {a.name for a in self.arenas}
        if not destinations or destinations.keys() - known:
            raise ValueError("missing or unknown migration arena")
        for domain in destinations.values():
            _domain(domain)
        moves = tuple(a for a in self.arenas if a.name in destinations)
        if any(a.domain == destinations[a.name] for a in moves):
            raise ValueError("migration requires a different domain")
        incoming = tuple(sum(a.size for a in moves if destinations[a.name] == i)
                         for i in (0, 1))
        staged_free = tuple(n - m for n, m in zip(self.free, incoming, strict=True))
        if min(staged_free) < 0:
            raise ValueError("migration peak exceeds local capacity")
        replacement = Layout(self.domains, tuple(
            Arena(a.name, destinations[a.name], a.size) if a.name in destinations else a
            for a in self.arenas
        ))
        moved = sum(incoming)
        chunk_limit = min(host_staging, max(a.size for a in moves))
        chunks = sum((a.size + chunk_limit - 1) // chunk_limit for a in moves)
        return Migration(replacement, incoming, staged_free, moved, moved, chunk_limit, chunks)


@dataclass(frozen=True)
class Migration:
    replacement: Layout
    transient_hbm_bytes: tuple[int, int]
    free_while_staged: tuple[int, int]
    device_to_host_bytes: int
    host_to_device_bytes: int
    host_staging_bytes: int
    chunks: int
