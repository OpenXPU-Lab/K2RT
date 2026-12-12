"""In-process twin PD mock. Imports only Python standard-library code and chain contracts."""
from dataclasses import dataclass
from struct import iter_unpack, pack, unpack
from threading import get_ident

if __package__:
    from .chain import ALIGNMENT, AmbiguousCompletion
else:
    from chain import ALIGNMENT, AmbiguousCompletion

BACKEND = "k2rt.mock.independent-address-spaces/v1"


@dataclass(frozen=True)
class Address:
    owner: object
    offset: int


class MockLane:
    """A bounded byte-address space with a signed i16 affine stage executor."""

    def __init__(self, pd, capacity, fault=None):
        self.pd = pd
        self.capacity = capacity
        self.fault = fault
        self.thread = get_ident()
        self.identity = object()
        self.memory = {}
        self.cursor = ALIGNMENT
        self.closed = False
        self.counters = dict(pd=pd, live=0, peak=0, allocations=0, frees=0,
                             h2d_bytes=0, d2h_bytes=0, launches=0, cleared_bytes=0)
        self.events = []

    def _own(self):
        if self.closed or self.thread != get_ident():
            raise RuntimeError("wrong mock owner thread or retired lane")

    def describe(self):
        self._own()
        return BACKEND, self.pd, f"mock-pd{self.pd}/{id(self.identity)}"

    def allocate(self, size):
        self._own()
        if type(size) is not int or size <= 0:
            raise ValueError("invalid mock allocation size")
        extent = -(-size // ALIGNMENT) * ALIGNMENT
        if self.counters["live"] + extent > self.capacity:
            raise MemoryError("mock PD capacity exceeded")
        addr = Address(self.identity, self.cursor)
        self.cursor += extent
        self.memory[addr] = (bytearray(size), extent)
        self.counters["live"] += extent
        self.counters["peak"] = max(self.counters["peak"], self.counters["live"])
        self.counters["allocations"] += 1
        return addr

    def _bytes(self, addr):
        self._own()
        if not isinstance(addr, Address) or addr.owner is not self.identity or addr not in self.memory:
            raise ValueError("foreign or stale mock address")
        return self.memory[addr][0]

    def _span(self, addr, offset, count):
        data = self._bytes(addr)
        if type(offset) is not int or type(count) is not int or offset < 0 or count < 0 or offset + count > len(data):
            raise ValueError("mock access exceeds allocation")
        return memoryview(data)[offset:offset + count]

    def write(self, addr, offset, data):
        self._span(addr, offset, len(data))[:] = data
        self.counters["h2d_bytes"] += len(data)
        self.events.append(("h2d", len(data)))

    def read(self, addr, offset, count):
        data = bytes(self._span(addr, offset, count))
        self.counters["d2h_bytes"] += count
        self.events.append(("d2h", count))
        return data

    def clear(self, addr):
        data = self._bytes(addr)
        data[:] = bytes(len(data))
        self.counters["cleared_bytes"] += len(data)

    def execute(self, stage, inp, weight, state, scratch, out):
        source, coeffs, target = self._bytes(inp), self._bytes(weight), self._bytes(out)
        if len(target) != len(source) or len(source) % 2 or len(coeffs) < 4:
            raise ValueError("mock affine geometry")
        multiplier, bias = unpack("<hh", coeffs[:4])
        self.counters["launches"] += 1
        self.events.append(("execute", stage.name))
        if self.fault == stage.name:
            raise AmbiguousCompletion(f"mock PD{self.pd} accepted {stage.name} without completion")
        if state is not None:
            state_data = self._bytes(state)
            if any(state_data):
                raise ValueError("mock state was not initialized")
            state_data[0] = 1
        result = b"".join(pack("<h", ((n * multiplier + bias + 32768) % 65536) - 32768)
                          for (n,) in iter_unpack("<h", source))
        if scratch is not None:
            scratch_data = self._bytes(scratch)
            scratch_data[:min(len(scratch_data), len(result))] = result[:len(scratch_data)]
        target[:] = result

    def free(self, addr):
        self._bytes(addr)
        _, extent = self.memory.pop(addr)
        self.counters["live"] -= extent
        self.counters["frees"] += 1

    def stats(self):
        self._own()
        return self.counters.copy()

    def close(self):
        self._own()
        for buf in tuple(self.memory):
            self.free(buf)
        self.closed = True
