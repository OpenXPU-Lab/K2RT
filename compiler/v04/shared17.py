# SPDX-License-Identifier: Apache-2.0
"""Verify shared projection storage and compact complete immutable arenas."""

from bisect import bisect_right
from collections import defaultdict
from dataclasses import replace

from compiler.portfolio import digest

from .commands import Copy, Launch, View, check_launch, check_view
from .packed_graph import GUARD
from .paired_tiles15 import Projection, Status, depth_chunks


def row_backend(variant):
    if variant == "paired":
        from . import multi17

        return multi17
    if variant == "three":
        from . import multi17_three

        return multi17_three
    raise ValueError("unrecognized native row projections")


def multi_template(k, n, rows, variant, compact=False):
    """Build shape-only views, with code/scale extents equal to Stream16."""
    groups = k // 32
    shape = rows, n, groups, n
    if rows == 28:
        if compact:
            from tensor.kl1_hpc_dense_compact import chain as backend
        else:
            from tensor.kl1_hpc_dense import scaleadd as backend

        src_bytes, code_bytes, meta_bytes, weight_bytes, scale_bytes, partial_bytes, output_bytes = backend.spans(shape)
    else:
        backend = row_backend(variant)
        src_bytes, _, _ = backend.pack_spans((rows, groups))
        code_bytes, weight_bytes, scale_bytes, meta_bytes, output_bytes = backend.product_spans(shape)
    if src_bytes != rows*k*4:
        raise ValueError("multi-row projection source depth")
    source = View(0, 0, 0, src_bytes)
    cursor, guards = 0, []

    def reserve(size):
        nonlocal cursor
        view = View(0, 1, cursor + len(GUARD), size)
        end = view.offset + view.size
        guards.extend(((View(0, 1, cursor, len(GUARD)), GUARD), (View(0, 1, end, len(GUARD)), GUARD)))
        cursor = end + len(GUARD)
        return view

    codes, meta, weights, scales, output = map(reserve, (code_bytes, meta_bytes, weight_bytes, scale_bytes, output_bytes))
    if rows == 28:
        partial = reserve(partial_bytes)
        commands = backend.lower(0, source, codes, meta, weights, scales, partial, output, shape,
                                 {(0, 0): source.size, (0, 1): cursor})
    else:
        commands = backend.lower_multi(0, source, codes, meta, weights, scales, output, shape,
                                       {(0, 0): source.size, (0, 1): cursor})
    status = Status(meta, tuple(offset + 4 for offset in range(0, meta_bytes, 64)))
    return Projection(View(0, 1, 0, cursor), b"", tuple(guards), (status,), output, n,
                      commands, depth_chunks(k), (n,))


def shared_inventory(selections, transfers):
    used = [{entry[0] for panels in step.values() for entry in panels} for step in selections]
    if len(used) < 2 or not (shared := used[0].intersection(*used[1:])):
        raise ValueError("no shared projection constants across complete steps")
    by_owner = defaultdict(list)
    for transfer in transfers:
        part = transfer.constant
        by_owner[part.owner].extend((start, start + length) for start, length in part.fragments)
    for intervals in by_owner.values():
        intervals.sort()
        if any(end > following for (_, end), (following, _) in zip(intervals, intervals[1:])):
            raise ValueError("overlapping projection weights require a common tiling")
    return dict(resident_projection_blocks=len(transfers), shared_projection_blocks=len(shared),
                shared_projection_bytes=sum(transfer.view.size for transfer in transfers if transfer.constant in shared),
                resident_projection_blocks_by_step=[len(blocks) for blocks in used])


def compact(plan, weights, packing):
    """Discard unused packed weights and move live originals inside their allocation."""
    by_slot = defaultdict(list)
    for weight in weights:
        by_slot[weight.view.owner, weight.view.allocation].append(weight.view)
    starts = {}
    for slot, views in by_slot.items():
        views.sort(key=lambda view: view.offset)
        if any(a.offset + a.size > b.offset for a, b in zip(views, views[1:])):
            raise ValueError("overlapping original weight spans")
        starts[slot] = tuple(view.offset for view in views)
    packed = {entry.destination for entry in packing}
    if any(entry.source != entry.destination or entry.source not in
           by_slot[entry.source.owner, entry.source.allocation] for entry in packing):
        raise ValueError("shared storage requires dedicated original weight allocations")

    def member(view):
        slot = view.owner, view.allocation
        if slot not in by_slot:
            return None
        index = bisect_right(starts[slot], view.offset) - 1
        if index < 0 or view.offset + view.size > by_slot[slot][index].offset + by_slot[slot][index].size:
            raise ValueError("reference outside a dedicated original weight span")
        return by_slot[slot][index]

    def command_views(command):
        if isinstance(command, Launch):
            return (v for v in command.arguments if isinstance(v, View))
        if isinstance(command, Copy):
            return command.source, command.destination
        return ()

    live = set()
    for step in plan.steps:
        live.update(filter(None, map(member, step.io.values())))
        for command in step.commands:
            live.update(filter(None, map(member, command_views(command))))
    if live & packed:
        raise ValueError("shared lowering left a live SIMD packed weight")

    capacities = {slot: size for slot, size in plan.capacities.items() if slot not in by_slot}
    moved = {}
    for slot, views in by_slot.items():
        end = 0
        for view in views:
            if view in live:
                start = (end + 63) & -64
                moved[view] = replace(view, offset=start)
                end = start + view.size
        if end:
            capacities[slot] = (end + 63) & -64

    def relocate(view):
        if not isinstance(view, View) or (original := member(view)) is None:
            return view
        return replace(view, offset=moved[original].offset + view.offset-original.offset)

    def rewrite(command):
        if isinstance(command, Launch):
            command = replace(command, arguments=tuple(map(relocate, command.arguments)))
            check_launch(command, command.kernel, capacities)
        if isinstance(command, Copy):
            command = replace(command, source=relocate(command.source), destination=relocate(command.destination))
            for view in (command.source, command.destination):
                check_view(view, capacities, alignment=64)
        return command

    steps = tuple(replace(step, commands=tuple(map(rewrite, step.commands)),
                          io={key: relocate(view) for key, view in step.io.items()}) for step in plan.steps)
    retained = tuple(replace(weight, view=moved[weight.view]) for weight in weights if weight.view in moved)
    summary = dict(plan.shared_weights,
                   removed_simd_weight_bytes=sum(view.size for view in packed),
                   retained_original_weight_bytes=sum(v.size for v in moved.values()),
                   eliminated_original_arena_bytes=sum(plan.capacities[slot] - capacities.get(slot, 0)
                                                       for slot in by_slot))
    seal = digest(dict(lowering=plan.digest, allocations=[(*slot, size) for slot, size in sorted(capacities.items())],
                       original_weights=[(vars(weight.view), weight.file_offset) for weight in retained]))
    return replace(plan, steps=steps, capacities=capacities, digest=seal, shared_weights=summary), retained
