# SPDX-License-Identifier: Apache-2.0
"""Owner-bound, versioned tensor views for synchronous graph execution."""

from dataclasses import dataclass, field
from enum import Enum
from itertools import combinations, count
from math import prod
from os import getpid
from threading import current_thread


_WIDTH = {"f16": 2, "f32": 4, "u32": 4, "i32": 4, "u8": 1, "i8": 1}
_IDS = count(1)


class Space(str, Enum):
    HOST = "host"
    HBM = "hbm"
    L3 = "l3"


class Access(str, Enum):
    READ = "read"
    WRITE = "write"
    READ_WRITE = "read-write"


def _uint(value, minimum=0):
    return type(value) is int and minimum <= value < 2**64


def _label(value):
    return type(value) is str and bool(value.strip())


def _identity(value, minimum):
    return _label(value) or _uint(value, minimum)


@dataclass(frozen=True)
class Allocation:
    space: Space
    pd: int | None
    pool: int | None
    owner: str
    session: int | str
    generation: int
    handle: int | str
    capacity: int
    access: Access = Access.READ_WRITE

    def __post_init__(self):
        if (not isinstance(self.space, Space) or not _label(self.owner)
                or not _identity(self.session, 1) or not _uint(self.generation, 1)
                or not _identity(self.handle, 0) or not _uint(self.capacity, 1)
                or not isinstance(self.access, Access)):
            raise ValueError("invalid allocation identity or capacity")
        if self.space is Space.HOST:
            if self.pd is not None or self.pool is not None:
                raise ValueError("host allocation has no device domain or pool")
        elif not _uint(self.pd) or not _uint(self.pool):
            raise ValueError("device allocation needs a physical domain and pool")

    @property
    def key(self):
        # A different placement or owner label cannot disguise a reused live handle.
        return self.pd, self.session, self.handle


@dataclass(frozen=True)
class Endpoint:
    allocation: Allocation
    offset: int
    extent: int
    dtype: str
    shape: tuple
    layout: str
    access: Access
    write_id: int

    def __post_init__(self):
        if (not isinstance(self.allocation, Allocation) or type(self.dtype) is not str
                or self.dtype not in _WIDTH or not _label(self.layout)
                or type(self.shape) is not tuple or not self.shape
                or not all(_uint(dimension, 1) for dimension in self.shape)
                or not _uint(self.offset) or not _uint(self.extent, 1)
                or not isinstance(self.access, Access) or not _uint(self.write_id, 1)):
            raise ValueError("invalid tensor endpoint")
        width = _WIDTH[self.dtype]
        if (self.offset % width or self.extent % width or self.extent < prod(self.shape) * width
                or self.stop > self.allocation.capacity):
            raise ValueError("invalid tensor alignment or allocation extent")
        if self.allocation.access not in (Access.READ_WRITE, self.access):
            raise ValueError("tensor access exceeds allocation permission")

    @property
    def stop(self):
        return self.offset + self.extent


def overlaps(left, right):
    return (left.allocation.key == right.allocation.key
            and left.offset < right.stop and right.offset < left.stop)


@dataclass(frozen=True)
class Execution:
    reads: tuple[Endpoint, ...]
    writes: tuple[Endpoint, ...]
    protect: tuple[Endpoint, ...]


@dataclass
class _Binding:
    allocation: Allocation
    attest: object
    release: object
    readback: object
    contents: dict = field(default_factory=dict)
    tickets: dict = field(default_factory=dict)
    claimed: list = field(default_factory=list)
    readonly: list = field(default_factory=list)

    def validate_target(self, endpoint):
        if endpoint.access is Access.READ:
            raise ValueError("an uninitialized destination needs write permission")
        if any(endpoint.offset < right and left < endpoint.stop for left, right in self.readonly):
            raise ValueError("destination overlaps a read-only tensor extent")

    def claim(self, endpoint):
        """Remember the union of extents that can no longer be imported as initial values."""
        start, stop = endpoint.offset, endpoint.stop
        remainder = []
        for left, right in self.claimed:
            if start <= right and left <= stop:
                start, stop = min(start, left), max(stop, right)
            else:
                remainder.append((left, right))
        self.claimed = sorted([*remainder, (start, stop)])

    def consume(self, endpoint):
        """Retire stale tickets and every old value that might be overwritten."""
        self.contents = {version: value for version, value in self.contents.items()
                         if not overlaps(value, endpoint)}
        self.tickets = {version: value for version, value in self.tickets.items()
                        if version > endpoint.write_id or not overlaps(value, endpoint)}


class EndpointLease:
    """Pin synchronous executions to one owning process and thread.

    Registration attests the physical identity using `attest(allocation) -> True`.
    Owners must serialize writes through this lease and attest any imported initial
    value themselves. Optional synchronous `readback(endpoint) -> bytes`
    physically checks the read and preserved values before and after each
    successful callback.
    """

    def __init__(self):
        self._owner = getpid(), current_thread()
        self._bindings = {}
        self._retired = {}
        self._inflight = None
        self._observed = {}
        self._releasing = None
        self._in_callback = False

    def _owned(self):
        if self._owner != (getpid(), current_thread()) or self._in_callback:
            raise RuntimeError("endpoint lease requires its owning thread outside provider callbacks")

    def _idle(self):
        self._owned()
        if self._inflight is not None or self._releasing is not None:
            raise RuntimeError("endpoint lease is in flight or awaiting recovery")

    def _call(self, callback, value):
        self._in_callback = True
        try:
            return callback(value)
        finally:
            self._in_callback = False

    @property
    def allocations(self):
        self._owned()
        return tuple(binding.allocation for binding in self._bindings.values())

    @property
    def readback_allocations(self):
        """List allocations where execution performs diagnostic readback."""
        self._owned()
        return tuple(binding.allocation for binding in self._bindings.values() if binding.readback is not None)

    @property
    def held(self):
        self._owned()
        return self._inflight is not None or self._releasing is not None

    def register(self, allocation, *, attest, release=None, readback=None):
        self._idle()
        if (not isinstance(allocation, Allocation) or not callable(attest)
                or (release is not None and not callable(release))
                or (readback is not None and not callable(readback))):
            raise ValueError("invalid allocation registration")
        if allocation.key in self._bindings or allocation.generation <= self._retired.get(allocation.key, 0):
            raise ValueError("duplicate allocation or retired allocation generation")
        if self._call(attest, allocation) is not True:
            raise ValueError("allocation owner did not attest live identity")
        self._bindings[allocation.key] = _Binding(allocation, attest, release, readback)

    def _binding(self, allocation):
        if not isinstance(allocation, Allocation):
            raise ValueError("allocation descriptor required")
        binding = self._bindings.get(allocation.key)
        if binding is None or binding.allocation != allocation:
            raise ValueError("allocation is foreign or stale")
        if self._call(binding.attest, allocation) is not True:
            raise ValueError("allocation owner did not attest live identity")
        return binding

    def validate_location(self, value):
        self._idle()
        self._binding(value.allocation if isinstance(value, Endpoint) else value)
        return True

    def validate_target(self, allocation, *, offset, extent, dtype, shape, layout, access=Access.READ_WRITE):
        """Preflight a destination range without issuing a content ticket."""
        self._idle()
        value = Endpoint(allocation, offset, extent, dtype, shape, layout, access, 1)
        self._binding(allocation).validate_target(value)
        return True

    def endpoint(self, allocation, *, offset, extent, dtype, shape, layout, access, initialized=False):
        """Import a value or issue a write ticket within the allocation's permissions.

        Importing a READ view seals that byte range for this allocation generation.
        Use READ_WRITE for imported contents that may be overwritten by a later step.
        """
        self._idle()
        value = Endpoint(allocation, offset, extent, dtype, shape, layout, access, next(_IDS))
        binding = self._binding(allocation)
        if type(initialized) is not bool:
            raise ValueError("invalid tensor import flag")
        if initialized:
            if access is Access.WRITE:
                raise ValueError("an imported tensor needs read permission")
            if any(offset < right and left < value.stop for left, right in binding.claimed):
                raise ValueError("initial tensor import would alias an already claimed extent")
            binding.contents[value.write_id] = value
            if access is Access.READ:
                binding.readonly.append((offset, value.stop))
        else:
            binding.validate_target(value)
            binding.tickets[value.write_id] = value
        binding.claim(value)
        return value

    def _validate(self, endpoint, write):
        if not isinstance(endpoint, Endpoint):
            raise ValueError("tensor endpoint required")
        binding = self._binding(endpoint.allocation)
        values = binding.tickets if write else binding.contents
        if values.get(endpoint.write_id) != endpoint:
            raise ValueError("tensor content is stale, uninitialized or already used")
        if (write and endpoint.access is Access.READ) or (not write and endpoint.access is Access.WRITE):
            raise ValueError("tensor endpoint lacks requested access")
        return binding

    def validate(self, endpoint, *, write=False):
        self._idle()
        if type(write) is not bool:
            raise ValueError("invalid tensor access mode")
        self._validate(endpoint, write)
        return True

    def _snapshot(self, endpoint, binding):
        raw = self._call(binding.readback, endpoint)
        if type(raw) is not bytes or len(raw) != endpoint.extent:
            raise RuntimeError("invalid readback for preserved tensor extent")
        return raw

    def execute(self, reads, writes, callback, *, protect=(), fence=None):
        """Reserve new output versions, call the provider, and commit after completion.

        The callback receives an Execution containing the exact reserved endpoints.
        If provided, the fence must return True after confirming the full submission
        completed. With no fence, returning normally from the callback certifies
        synchronous completion. An uncertain failure invalidates outputs and holds
        the lease until an independent recovery callback confirms drain.
        """
        self._idle()
        if (any(type(values) is not tuple for values in (reads, writes, protect))
                or not (reads or writes) or not callable(callback) or (fence is not None and not callable(fence))):
            raise ValueError("invalid tensor execution dependencies or callbacks")
        sources = (*reads, *protect)
        source_bindings = tuple(self._validate(value, False) for value in sources)
        destinations = tuple(self._validate(value, True) for value in writes)
        if any(overlaps(a, b) for a, b in combinations((*sources, *writes), 2)):
            raise ValueError("aliased or duplicate execution endpoints")
        observed = {value: self._snapshot(value, binding)
                    for value, binding in zip(sources, source_bindings, strict=True)
                    if binding.readback is not None}
        use = Execution(reads, writes, protect)
        self._observed = observed
        self._inflight = use
        for value, binding in zip(writes, destinations, strict=True):
            binding.consume(value)
        result = self._call(callback, use)
        if fence is not None and self._call(fence, use) is not True:
            raise RuntimeError("endpoint execution completion was not confirmed")
        for allocation in dict.fromkeys(value.allocation for value in (*sources, *writes)):
            self._binding(allocation)
        for value, expected in observed.items():
            if self._snapshot(value, self._bindings[value.allocation.key]) != expected:
                raise RuntimeError("preserved endpoint contents changed")
        for value, binding in zip(writes, destinations, strict=True):
            binding.contents[value.write_id] = value
        self._observed = {}
        self._inflight = None
        return result, writes

    def recover(self, fence, *, preserved=None):
        """Confirm drain and keep only input or protected content proven unchanged.

        A baseline readback must match after drain. Where no readback exists,
        an independent `preserved(endpoint) -> True` must attest that exact
        endpoint's content survived or was inaccessible to the provider.
        Failed writes stay invalid after recovery.
        """
        self._owned()
        use = self._inflight
        if use is None or not callable(fence) or (preserved is not None and not callable(preserved)):
            raise ValueError("recovery needs a held execution and a completion callback")
        if self._call(fence, use) is not True:
            raise RuntimeError("endpoint execution remains in flight")
        for value in use.writes:
            self._bindings[value.allocation.key].consume(value)
        for value in (*use.reads, *use.protect):
            binding = self._bindings[value.allocation.key]
            try:
                self._binding(value.allocation)
                if value in self._observed:
                    clean = self._snapshot(value, binding) == self._observed[value]
                else:
                    clean = preserved is not None and self._call(preserved, value) is True
            except Exception:
                clean = False
            if not clean:
                binding.contents.pop(value.write_id, None)
        self._observed = {}
        self._inflight = None

    def release(self, allocation):
        """Release an allocation only after the provider confirms its owner is idle."""
        self._idle()
        binding = self._binding(allocation)
        if binding.release is not None:
            self._releasing = allocation
            if self._call(binding.release, allocation) is not True:
                raise RuntimeError("allocation release not confirmed")
        self._retire(allocation)

    def _retire(self, allocation):
        self._retired[allocation.key] = allocation.generation
        del self._bindings[allocation.key]
        self._releasing = None

    def recover_release(self, confirm):
        """Retire a held release after independent confirmation of physical release."""
        self._owned()
        allocation = self._releasing
        if allocation is None or not callable(confirm):
            raise ValueError("release recovery needs a held allocation and a confirmation callback")
        if self._call(confirm, allocation) is not True:
            raise RuntimeError("allocation release remains unconfirmed")
        self._retire(allocation)
