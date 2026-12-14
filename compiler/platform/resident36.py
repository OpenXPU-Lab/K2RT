# SPDX-License-Identifier: Apache-2.0
"""Executable Portfolio boundaries backed by live endpoint leases."""

from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from math import prod
from types import MappingProxyType

from compiler.portfolio import check, pin
from runtime.endpoints36 import Access, Allocation, Endpoint, Space


class Movement(str, Enum):
    H2D = "h2d"
    D2D_LOCAL = "d2d-local"
    D2D_CROSS_PD = "d2d-cross-pd"
    D2H = "d2h"

    @classmethod
    def between(cls, source, destination):
        if source is None:
            check(destination is not None, "movement needs a device endpoint")
            return cls.H2D
        if destination is None:
            return cls.D2H
        return cls.D2D_LOCAL if source.allocation.pd == destination.allocation.pd else cls.D2D_CROSS_PD


@dataclass(frozen=True)
class EndpointSlot:
    """Fixed allocation and tensor view. A fresh write ticket is minted per invocation."""

    allocation: Allocation
    offset: int
    extent: int
    dtype: str
    shape: tuple
    layout: str

    @classmethod
    def from_endpoint(cls, endpoint):
        check(isinstance(endpoint, Endpoint), "device endpoint required")
        return cls(endpoint.allocation, endpoint.offset, endpoint.extent, endpoint.dtype,
                   endpoint.shape, endpoint.layout)

    def ticket(self, lease):
        return lease.endpoint(self.allocation, offset=self.offset, extent=self.extent, dtype=self.dtype,
                              shape=self.shape, layout=self.layout, access=Access.READ_WRITE)

    def validate_target(self, lease):
        return lease.validate_target(self.allocation, offset=self.offset, extent=self.extent, dtype=self.dtype,
                                     shape=self.shape, layout=self.layout, access=Access.READ_WRITE)

    def attest(self, tensor, storage, pd_pools, lease):
        allocation = self.allocation
        check(isinstance(allocation, Allocation) and allocation.space in (Space.HBM, Space.L3)
              and type(allocation.pd) is int and 0 <= allocation.pd < len(pd_pools),
              "device allocation domain or memory space does not match graph")
        pools = pd_pools[allocation.pd]
        pool_index = 0 if allocation.space is Space.HBM else 1
        check(len(pools) > pool_index and pools[pool_index] == allocation.pool == storage.pool
              and allocation.owner == storage.owner and storage.resident
              and (self.dtype, self.shape, self.extent, self.layout)
              == (tensor.dtype, tensor.shape, tensor.nbytes, storage.view.layout)
              and self.extent == storage.nbytes and type(self.offset) is int
              and self.offset % (tensor.nbytes // prod(tensor.shape)) == 0
              and 0 <= self.offset <= allocation.capacity - self.extent,
              "device endpoint owner, pool or tensor extent/layout differs from graph")
        check(lease.validate_location(allocation) is True, "device allocation rejected by endpoint lease")

    def validate(self, value, lease):
        check(self == self.from_endpoint(value) and lease.validate(value) is True,
              "device value does not match its live graph endpoint")


def slot_geometry(slots, source, target):
    """Pin measured layouts and backing structure independently of live handle values."""
    check(type(slots) is tuple and len(slots) == 2, "expected source and destination slot maps")
    backings = {}
    geometry = []
    for mapping, frontier in zip(slots, (source, target), strict=True):
        endpoints = []
        for name, _ in frontier:
            if name in mapping:
                slot = mapping[name]
                check(isinstance(slot, EndpointSlot) and isinstance(slot.allocation, Allocation),
                      "invalid device slot specification")
                a = slot.allocation
                backing = backings.setdefault(a.key, len(backings))
                endpoints.append((name, a.space, a.pd, a.pool, a.capacity, a.access, backing,
                                  slot.offset, slot.extent, slot.dtype, slot.shape, slot.layout))
        check(len(endpoints) == len(mapping), "device slot is outside graph frontier")
        geometry.append(tuple(endpoints))
    return tuple(geometry)


def check_disjoint(slots):
    for a, b in combinations(slots, 2):
        left = a.allocation.pd, a.allocation.session, a.allocation.handle
        right = b.allocation.pd, b.allocation.session, b.allocation.handle
        check(left != right or a.offset + a.extent <= b.offset
              or b.offset + b.extent <= a.offset, "graph tensor endpoints alias")


@dataclass(frozen=True)
class RegionExecution:
    """Only a provider's declared dependencies, keyed by logical tensor name."""

    reads: MappingProxyType
    writes: MappingProxyType


@dataclass(frozen=True)
class TransferCompletion:
    """Independent completion evidence from the selected transfer service."""

    movement: Movement
    proof: str
    h2d_bytes: int = 0
    d2d_bytes: int = 0
    d2h_bytes: int = 0
    host_bytes: bytes | None = None

    def validate(self, movement, size):
        counters = self.h2d_bytes, self.d2d_bytes, self.d2h_bytes
        expected = (size if movement is Movement.H2D else 0,
                    size if movement in (Movement.D2D_LOCAL, Movement.D2D_CROSS_PD) else 0,
                    size if movement is Movement.D2H else 0)
        check(self.movement is movement and pin(self.proof) and all(type(n) is int for n in counters)
              and counters == expected and (type(self.host_bytes) is bytes and len(self.host_bytes) == size
                                            if movement is Movement.D2H else self.host_bytes is None),
              "movement route, completion counters or host result differ from its contract")
