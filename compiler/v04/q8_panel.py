"""Shared 32-output by 128-input Q8_0 panel layout and layout rewrite."""

from dataclasses import dataclass, replace

from .commands import Copy, Operation, View, check_view, overlaps


@dataclass(frozen=True)
class PanelShape:
    outputs: int
    inputs: int

    @property
    def group_bytes(self):
        return 32 * (self.inputs // 32) * 34

    @property
    def bytes(self):
        return self.outputs // 32 * self.group_bytes


@dataclass(frozen=True)
class Packing:
    source: View
    destination: View
    shape: PanelShape


def packed_q8_chunks(stream, file_offset, shape, limit):
    """Yield bounded, offset-bearing panels while preserving every Q8_0 block."""
    import numpy as np

    if not (shape.outputs > 0 and shape.outputs % 32 == 0 and shape.inputs > 0 and shape.inputs % 128 == 0):
        raise ValueError("Q8_0 panels require groups of 32 output and 128 input elements")
    limit_groups = max(1, limit // shape.group_bytes)
    for group in range(0, shape.outputs // 32, limit_groups):
        groups = min(limit_groups, shape.outputs // 32 - group)
        offset = group * shape.group_bytes
        size = groups * shape.group_bytes
        stream.seek(file_offset + offset)
        data = stream.read(size)
        if len(data) != size:
            raise ValueError("truncated Q8_0 weight span for panel packing")
        array = np.frombuffer(data, dtype="u1").reshape(groups, 32, shape.inputs // 128, 4, 34)
        yield offset, array.transpose(0, 2, 1, 3, 4).tobytes()


def rewrite(calls, capacities, raw, panel, enable, eligible):
    """Plan one shared packed representation per constant used across selected calls.

    The caller supplies the two typed signatures, policy and eligibility for its admitted images.
    """
    requested, other_views, locations = {}, {}, []
    for index, call in enumerate(calls):
        selected = set()
        for ordinal, op in enumerate(call):
            use_panel = isinstance(op, Operation) and op.signature == raw and enable(index) and eligible(op.arguments)
            if use_panel:
                source, outputs, inputs = op.arguments[0], op.arguments[-3], op.arguments[-2]
                shape = PanelShape(outputs, inputs)
                check_view(source, capacities, alignment=64)
                if source.size != shape.bytes or requested.setdefault(source, shape) != shape:
                    raise ValueError("ambiguous or incomplete Q8_0 weight shape")
                selected.add(ordinal)
            if isinstance(op, Operation):
                arguments = op.arguments[1:] if use_panel else op.arguments
                views = (argument for argument in arguments if isinstance(argument, View))
            elif isinstance(op, Copy):
                views = (op.source, op.destination)
            else:
                continue
            for view in views:
                key = view.owner, view.allocation
                if key not in other_views:
                    other_views[key] = set()
                other_views[key].add(view)
        locations.append(selected)

    packed, result = {}, dict(capacities)
    for source, shape in requested.items():
        key = source.owner, source.allocation
        destination = source
        if any(overlaps(source, view) for view in other_views.get(key, ())):
            slot = 1 + max(slot for pd, slot in capacities if pd == source.owner)
            key = source.owner, slot
            offset = (result.get(key, 0) + 63) // 64 * 64
            destination = View(source.owner, slot, offset, source.size)
            result[key] = offset + source.size
        packed[source] = Packing(source, destination, shape)
    # Independent sources must never overwrite the same region with conflicting values.
    by_allocation = {}
    for packing in packed.values():
        target = packing.destination
        by_allocation.setdefault((target.owner, target.allocation), []).append(target)
    for views in by_allocation.values():
        ordered = sorted(views, key=lambda view: view.offset)
        if any(overlaps(a, b) for a, b in zip(ordered, ordered[1:])):
            raise ValueError("overlapping Q8_0 panel outputs")

    output = []
    for call, locations in zip(calls, locations, strict=True):
        output.append(tuple(replace(op, signature=panel, arguments=(packed[op.arguments[0]].destination, *op.arguments[1:]))
                            if ordinal in locations else op for ordinal, op in enumerate(call)))
    return tuple(output), result, tuple(packed.values())
