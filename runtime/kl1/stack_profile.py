# SPDX-License-Identifier: Apache-2.0
"""Plain decoder geometry and the independent KL1 Stack 1.3 shape screen."""
from dataclasses import dataclass

ROLES = ("q", "k", "v", "o", "gate", "up", "down")
_HEADS = ((128, 16, 2), (64, 32, 4))
_FFN = (5632, 6144)
_MAX_ROWS = 129


def _axis(x):
    return type(x) is int and 0 < x <= 0xFFFFFFFF


@dataclass(frozen=True)
class StackGeometry:
    """Logical K,N dimensions only. No device, allocation, storage or policy."""
    hidden: int
    dim: int
    heads: int
    kv_heads: int
    widths: tuple[int, ...]

    def __post_init__(self):
        if (type(self.widths) is not tuple or not _axis(len(self.widths))
                or not all(map(_axis, self.widths))
                or not all(map(_axis, (self.hidden, self.dim, self.heads, self.kv_heads)))
                or self.heads % self.kv_heads or not _axis(self.dim * self.heads)):
            raise ValueError("invalid decoder geometry")

    def projections(self, layer):
        if type(layer) is not int or not 0 <= layer < len(self.widths):
            raise ValueError("invalid decoder layer")
        h, q, v, f = self.hidden, self.dim * self.heads, self.dim * self.kv_heads, self.widths[layer]
        return ((h, q), (h, v), (h, v), (q, h), (h, f), (h, f), (f, h))


def _capacities(edition):
    if type(edition) is not str or edition not in ("short", "long"):
        raise ValueError("unknown KL1 edition")
    return (256, 512) if edition == "short" else (256, 512, 768, 1024)


def registry_shape(edition, extended):
    """The inventory's row bound and ordered whitelist. Zero means any valid M."""
    sizes = _capacities(edition)
    base = tuple((*heads, 0, s) for heads in _HEADS for s in sizes)
    allowed = tuple((*g, f) for g in base for f in _FFN) if extended else base
    return (1, _MAX_ROWS, 1), allowed


def require_stack(geometry, *, edition, capacity, max_rows):
    """Screen shape and the private root limit, never authorize execution.

    The full Session and native owner still check dtype, writer, RoPE, weights,
    scratch, quota, generations, position and other request-specific conditions.
    """
    if (type(geometry) is not StackGeometry
            or (geometry.dim, geometry.heads, geometry.kv_heads) not in _HEADS
            or geometry.hidden != geometry.dim * geometry.heads
            or any(f not in _FFN for f in geometry.widths)
            or not _axis(capacity) or capacity not in _capacities(edition)
            or not _axis(max_rows) or max_rows > _MAX_ROWS):
        raise ValueError("unsupported KL1 Stack 1.3 shape")
    # kv60_plan + block_plan + stack_plan. Bounds on M, hidden and F already
    # put the private scratch root far below root_plan's 1 GiB payload limit.
    layers = len(geometry.widths)
    kv = 4 * geometry.dim * geometry.kv_heads * capacity * layers
    index_mask = (4 + 8 * max_rows) * capacity
    norms = 4 * geometry.hidden * (2 * layers + 1)
    if kv + index_mask + norms > 1 << 30:
        raise ValueError("KL1 Stack private root exceeds Dense limit")
