"""Stack wide M1 projections in equal output-channel blocks after stacked.transform."""

import ctypes
from collections import defaultdict
from dataclasses import dataclass, replace

from .coalesce import interval_views
from .commands import Copy, Launch, View, check_launch, overlaps
from .matrix import FC, SIX, TRIPLE, require
from .stacked import PRODUCT, REDUCE


K = 2048
PLANE_COUNT = 3
SCALE_BYTES = 192
RECORD_BYTES = 256
MAX_N = 131072
MAX_CHUNK = MAX_N // (32 * PLANE_COUNT) * 32


@dataclass(frozen=True)
class ChunkLayout:
    outputs: int
    channels_per_chunk: int
    data: View


def _width(n):
    for count in range((n + MAX_CHUNK - 1) // MAX_CHUNK, n // 32 + 1):
        if n % (count * 32) == 0:
            return n // count
    raise ValueError("wide matrix width cannot be split into aligned equal chunks")


def _activation(encoder):
    _, _, hi, lo, tail, meta, k, rows, physical = encoder.arguments
    if (k, rows, physical) != (K, 1, 32):
        return None
    plane = physical * k
    if meta.size != RECORD_BYTES or hi.size != plane or (lo, tail) != tuple(
            replace(hi, offset=hi.offset + i * plane) for i in (1, 2)):
        return None
    return replace(hi, size=3 * plane), replace(meta, size=SCALE_BYTES)


def _contains(outer, inner):
    return ((outer.owner, outer.allocation) == (inner.owner, inner.allocation)
            and outer.offset <= inner.offset and inner.offset + inner.size <= outer.offset + outer.size)


def _private_workspace(step, pos, workspace):
    if any(overlaps(workspace, view) for view in step.io.values()):
        return False
    updated = None
    for command in step.commands[pos + 2:]:
        touching = [view for view in interval_views(command) if overlaps(workspace, view)]
        if not touching:
            continue
        if isinstance(command, Launch) and command.kernel == FC and touching == [command.arguments[3]]:
            updated = touching[0]
            if _contains(updated, workspace):
                return True
        elif (isinstance(command, Launch) and command.kernel == SIX and updated is not None
              and all(view != command.arguments[-2] and _contains(updated, view) for view in touching)):
            updated = None
        else:
            return False
    return True


def _matches(steps, capacities, excluded_weights):
    matches = {}
    for phase, step in enumerate(steps):
        encoders = {}
        for pos, op in enumerate(step.commands):
            if isinstance(op, Copy):
                encoders.pop(op.destination.owner, None)
            if not isinstance(op, Launch):
                continue
            check_launch(op, op.kernel, capacities)
            pd = op.owner
            if op.kernel == TRIPLE:
                encoders[pd] = pos, _activation(op)
            elif op.kernel == FC:
                act, meta, weight, buf, physical, n, k, terms = op.arguments
                if (weight in excluded_weights or not MAX_CHUNK < n <= MAX_N or n % 32
                        or (physical, k, terms) != (32, K, 6) or pd not in encoders):
                    continue
                enc, activation = encoders[pd]
                if activation != (act, meta) or pos + 1 >= len(step.commands):
                    continue
                merge = step.commands[pos + 1]
                if not isinstance(merge, Launch) or merge.owner != pd or merge.kernel != SIX:
                    continue
                pitch = n * physical * 4
                parts = tuple(replace(buf, offset=buf.offset + 384 + i * pitch, size=pitch) for i in range(6))
                require(weight.size == PLANE_COUNT * n * k + SCALE_BYTES and buf.size == 6 * (pitch + 64),
                        "wide matrix weight or workspace size mismatch")
                if merge.arguments[-1] != n:
                    continue
                require(merge.arguments[:6] == parts and merge.arguments[-2].size >= n * 4,
                        "wide matrix reduction layout mismatch")
                if _private_workspace(step, pos, buf):
                    matches[phase, pos] = enc
            elif op.kernel != SIX:
                encoders.pop(pd, None)
    return matches


def _layouts(steps, matches):
    weights = {steps[phase].commands[pos].arguments[2] for phase, pos in matches}
    exclusive = set(weights)
    by_arena = defaultdict(list)
    for weight in weights:
        by_arena[weight.owner, weight.allocation].append(weight)
    for phase, step in enumerate(steps):
        refs = [(None, None, view) for view in step.io.values()]
        for pos, command in enumerate(step.commands):
            refs.extend((pos, command, view) for view in interval_views(command))
        for pos, command, view in refs:
            for weight in by_arena[view.owner, view.allocation]:
                if weight not in exclusive or not overlaps(weight, view):
                    continue
                if (phase, pos) not in matches or view != command.arguments[2] or view != weight:
                    exclusive.discard(weight)
    layouts = {}
    for weight in sorted(exclusive, key=lambda v: (v.owner, v.allocation, v.offset)):
        n = (weight.size - SCALE_BYTES) // (K * PLANE_COUNT)
        layouts[weight] = ChunkLayout(n, _width(n), replace(weight, size=weight.size - SCALE_BYTES))
    return layouts


def _needs_original(step, index, selected):
    original = step.commands[index]
    active, metadata = _activation(original)
    status = original.arguments[5]
    if any(overlaps(active, view) or overlaps(status, view) for view in step.io.values()):
        return True
    for pos in range(index + 1, len(step.commands)):
        command = step.commands[pos]
        if isinstance(command, Launch) and command.kernel == TRIPLE and command.arguments[2:5] == original.arguments[2:5]:
            # This overwrites all three old activation planes. Older metadata
            # has its own record and is still checked for additional readers.
            active = None
        for view in interval_views(command):
            if (active is not None and overlaps(active, view)) or overlaps(status, view):
                if selected.get(pos) == index and view in (active, metadata):
                    continue
                return True
    return False


def transform(steps, capacities, terms, *, excluded_weights=()):
    """Use one physical FC per block and keep output and weight maxima in place.

    Pass split codec destinations as excluded_weights. Unhandled views retain the
    ordinary command and upload path. Repacking requires every use of the
    weight to be eligible, and the single scale record keeps its old address.
    """
    require(terms in (6, 9), "invalid wide stack terms")
    steps = tuple(steps)
    caps = dict(capacities)
    matches = _matches(steps, capacities, frozenset(excluded_weights))
    layouts = _layouts(steps, matches)
    scratch = max((i for _, i in capacities), default=-1) + 1
    result = []
    for phase, step in enumerate(steps):
        compact, encoders, replacements, skipped = {}, {}, {}, set()
        status = defaultdict(int)
        selected = {pos: enc for (which, pos), enc in matches.items() if which == phase
                    and step.commands[pos].arguments[2] in layouts}
        for pos, op in enumerate(step.commands):
            enc = selected.get(pos)
            if enc is None:
                continue
            weight = op.arguments[2]
            pd = op.owner
            if enc not in compact:
                encoder = step.commands[enc]
                x, stats = encoder.arguments[:2]
                act = View(pd, scratch, 0, 32 * K)
                unit = View(pd, scratch + 1, 0, 128)
                keep = _needs_original(step, enc, selected)
                metadata = encoder.arguments[5]
                if keep:
                    metadata = View(pd, scratch + 2, status[pd], RECORD_BYTES)
                    status[pd] += RECORD_BYTES
                    key = pd, scratch + 2
                    caps[key] = max(caps.get(key, 0), status[pd])
                caps[pd, scratch] = act.size
                caps[pd, scratch + 1] = unit.size
                codes = tuple(replace(act, offset=i * K, size=K) for i in range(PLANE_COUNT))
                compact[enc] = act, unit, replace(metadata, size=SCALE_BYTES)
                launch = Launch(pd, TRIPLE, (x, stats, *codes, metadata, K, 1, 1))
                encoders[enc] = (encoder, launch) if keep else (launch,)
            act, unit, meta = compact[enc]
            layout = layouts[weight]
            count = layout.channels_per_chunk
            n = layout.outputs
            scales = replace(weight, offset=weight.offset + PLANE_COUNT * n * K, size=SCALE_BYTES)
            out = replace(op.arguments[3], size=64 + 4 * 32 * PLANE_COUNT * count)
            y = step.commands[pos + 1].arguments[-2]
            group = []
            for first in range(0, n, count):
                w = replace(layout.data, offset=layout.data.offset + PLANE_COUNT * first * K,
                            size=PLANE_COUNT * count * K)
                target = replace(y, offset=y.offset + first * 4, size=count * 4)
                product = Launch(pd, PRODUCT, (act, unit, w, out, PLANE_COUNT, 1, 32, PLANE_COUNT * count, K, 1))
                reduce = Launch(pd, REDUCE, (replace(out, offset=out.offset + 64, size=out.size - 64), meta, scales,
                                             target, count, 1, terms))
                group.extend((product, reduce))
            replacements[pos] = tuple(group)
            skipped.add(pos + 1)
        seq = tuple(command for pos, original in enumerate(step.commands) if pos not in skipped
                    for command in encoders.get(pos, replacements.get(pos, (original,))))
        result.append(replace(step, commands=seq))
    for step in result:
        for op in step.commands:
            if isinstance(op, Launch):
                check_launch(op, op.kernel, caps)
    return tuple(result), caps, layouts


def upload_chunks(native, view, packed, limit, layout, planes=PLANE_COUNT):
    """Upload a globally encoded ctypes buffer, writing its weight scales once."""
    n, count = layout.outputs, layout.channels_per_chunk
    plane = n * K
    require(type(limit) is int and limit > 0 and MAX_CHUNK < n <= MAX_N and 0 < count <= MAX_CHUNK
            and count % 32 == 0 and n % count == 0 and view.size == ctypes.sizeof(packed) == planes * (plane + 64)
            and planes in (2, 3) and layout.data == replace(view, size=planes * plane) and view.offset % 64 == 0,
            "invalid wide matrix upload layout")

    def write(destination, destination_offset, source_offset, size):
        for delta in range(0, size, limit):
            length = min(limit, size - delta)
            sub = replace(destination, offset=destination.offset + destination_offset + delta, size=length)
            native.call("upload", native.session, *native.location(sub), ctypes.byref(packed, source_offset + delta), length)

    for first in range(0, n, count):
        for index in range(planes):
            write(layout.data, planes * first * K + index * count * K, index * plane + first * K, count * K)
    write(view, planes * plane, planes * plane, planes * 64)
