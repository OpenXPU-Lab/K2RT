# SPDX-License-Identifier: Apache-2.0
"""Typed command compilation from caller-supplied kernels and storage views."""

from dataclasses import dataclass
from typing import Callable


BUFFER, U32, U64 = 1, 2, 3


@dataclass(frozen=True)
class View:
    owner: int
    allocation: int
    offset: int
    size: int


@dataclass(frozen=True)
class Signature:
    operation: str
    types: tuple[str, ...]
    layout: tuple[str, ...]


@dataclass(frozen=True)
class Kernel:
    signature: Signature
    symbol: str
    kinds: tuple[int, ...]
    cluster_count: int
    core_count: int
    capabilities: frozenset[str]
    pointer_spans: Callable[[tuple[int, ...]], tuple[int, ...]]
    cost: int = 0
    pointer_alignment: int = 64


@dataclass(frozen=True)
class Operation:
    owner: int
    signature: Signature
    arguments: tuple[View | int, ...]


@dataclass(frozen=True)
class Launch:
    owner: int
    kernel: Kernel
    arguments: tuple[View | int, ...]


@dataclass(frozen=True)
class Copy:
    source: View
    destination: View


@dataclass(frozen=True)
class Wait:
    owner: int


def overlaps(a, b):
    return (a.owner, a.allocation) == (b.owner, b.allocation) and (
        a.offset < b.offset + b.size and b.offset < a.offset + a.size
    )


def check_view(view, capacities, *, alignment=1):
    capacity = capacities.get((view.owner, view.allocation), 0)
    if (type(view.offset) is not int or type(view.size) is not int or view.offset < 0
            or view.size < 1 or view.offset % alignment or view.offset + view.size > capacity):
        raise ValueError(f"out-of-bounds or misaligned view {view}")


def check_launch(operation, candidate, capacities):
    if len(candidate.kinds) != len(operation.arguments):
        raise ValueError("argument count mismatch")
    views, scalars = [], []
    for kind, value in zip(candidate.kinds, operation.arguments, strict=True):
        if kind == BUFFER and isinstance(value, View):
            if value.owner != operation.owner:
                raise ValueError("foreign view requires explicit copy")
            check_view(value, capacities, alignment=candidate.pointer_alignment)
            views.append(value)
        elif kind in (U32, U64) and type(value) is int and 0 <= value < 1 << (32 if kind == U32 else 64):
            scalars.append(value)
        else:
            raise ValueError("argument type mismatch")
    for view, required in zip(views, candidate.pointer_spans(tuple(scalars)), strict=True):
        if not 0 <= required <= view.size:
            raise ValueError("kernel access exceeds admitted view")


def select_image(preference, available, *, catalog=None, operations=None):
    """Select among legal images before encoding or emitting commands.

    The order is a static compatibility policy. When concrete alternative
    operations have frozen defaults, only one may match the same edge.
    """
    from ..registry import Catalog, Registry
    if catalog is not None and (type(catalog) is not Catalog or operations is None):
        raise ValueError("expected a frozen provider catalog and concrete operations")

    def validate(entry):
        _, name = entry
        if name not in available:
            raise ValueError("image unavailable")
        if catalog is not None and not catalog.contains_operation(operations[name]):
            raise ValueError("no approved operation")

    priority = (lambda entry: entry[0]) if catalog is None else None
    return Registry.select(enumerate(preference), priority, validate,
                           "no approved or available image for this operation")[1]


def compile_commands(operations, registry, capacities, capabilities, *, catalog=None):
    """Choose a kernel for each operation and fence cross-owner dependencies."""
    from ..registry import Catalog, select_kernel
    installed = None
    if catalog is not None:
        if type(catalog) is not Catalog or isinstance(registry,Catalog):
            raise ValueError("expected kernels and one frozen provider catalog")
        installed,registry = tuple(registry),catalog
    commands = []
    decisions = []
    active = None
    for operation in operations:
        if isinstance(operation, Operation):
            kernel, record = select_kernel(operation, registry, capacities, capabilities, installed=installed)
            if record is not None:
                decisions.append(dict(record, operation=len(decisions)))
            if active is not None and active != operation.owner:
                commands.append(Wait(active))
            active = operation.owner
            commands.append(Launch(active, kernel, operation.arguments))
        else:
            if active is not None:
                commands.append(Wait(active))
                active = None
            if isinstance(operation, Copy):
                check_view(operation.source, capacities)
                check_view(operation.destination, capacities)
                if operation.source.size != operation.destination.size or overlaps(operation.source, operation.destination):
                    raise ValueError("incompatible copy views")
                commands.append(operation)
            elif operation is not None:
                raise TypeError(f"unrecognized operation {operation}")
    if active is not None:
        commands.append(Wait(active))
    return tuple(commands), tuple(decisions)


def lower(operations, registry, capacities, capabilities):
    return compile_commands(operations, registry, capacities, capabilities)[0]
