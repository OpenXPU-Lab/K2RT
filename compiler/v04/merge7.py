"""Merge adjacent same-activation projection products with independent scales."""

from bisect import bisect_right
from collections import defaultdict
import ctypes as c
from dataclasses import dataclass, replace
from hashlib import sha256

from . import rect, stacked, wide
from .coalesce import APERTURE, interval_views
from .commands import Copy, Launch, View, check_launch, check_view, overlaps
from .matrix import kernel, require
from .q8_panel import PanelShape
from .split import SplitWeight


SCALE = 64
BIN = "805b5ff22e51ec715fc2e24f1b495da84315b230cb63f41f903ed76950b0ba6e"
ELF = "a99c2e80462115faaefcc9cade5cb545bff67371ae56bdc4c8b6f25a01be90be"
IMAGE_SIZE = 4084


def _reducer_spans(args):
    rows, planes, terms, *widths = args
    require(1 <= rows <= 32 and (planes, terms) in ((2, 6), (3, 6), (3, 9))
            and all(n > 0 and n % 32 == 0 for n in widths) and planes * sum(widths) <= 131072,
            "merged reconstruction geometry")
    return (4 * sum(widths) * planes * (3 if rows == 1 else 96), 3 * SCALE,
            *(planes * SCALE,) * 3, *(4 * rows * n for n in widths))


REDUCE = kernel("k2rt_merge_sum", 8, 6, _reducer_spans)


def image(directory):
    data = (directory / "merge.bin").read_bytes()
    require(len(data) == IMAGE_SIZE and sha256(data).hexdigest() == BIN
            and sha256((directory / "merge.elf").read_bytes()).hexdigest() == ELF, "merge image")
    return {REDUCE.symbol: (dict(sha256=BIN, elf_sha256=ELF, payload_bytes=len(data), pc=0), data)}


@dataclass(frozen=True)
class Member:
    file_offset: int
    shape: PanelShape
    codes: View
    scales: View


@dataclass(frozen=True)
class MergedWeight:
    file_offset: int
    view: View
    planes: int
    members: tuple[Member, ...]


@dataclass(frozen=True)
class Projection:
    index: int
    product: Launch
    reduction: Launch
    weight: View
    rows: int
    planes: int
    terms: int


def _work_pair(product, reduction):
    if (not isinstance(product, Launch) or product.kernel not in (stacked.PRODUCT, wide.PRODUCT)
            or not isinstance(reduction, Launch) or product.owner != reduction.owner):
        return False
    expected = stacked.REDUCE if product.kernel == stacked.PRODUCT else wide.REDUCE
    reducer = rect.REDUCE if product.arguments[4] == 2 else expected
    out, calls = product.arguments[3], product.arguments[-1]
    return (reduction.kernel == reducer
            and reduction.arguments[0] == replace(out, offset=out.offset + calls * SCALE, size=out.size - calls * SCALE))


def _pair(index, product, reduction):
    if not _work_pair(product, reduction):
        return None
    _, _, w, _, planes, folds, physical, pitch, depth, calls = product.arguments
    expected = stacked.REDUCE if product.kernel == stacked.PRODUCT else wide.REDUCE
    if planes == 2 and reduction.kernel == rect.REDUCE:
        _, _, scales, target, n, rows, declared_folds = reduction.arguments
        if declared_folds != folds:
            return None
        terms = 6
    elif planes == 3 and reduction.kernel == expected:
        _, _, scales, target, n, dim, terms = reduction.arguments
        rows = 1 if product.kernel == stacked.PRODUCT else dim
        if product.kernel == stacked.PRODUCT and dim != folds:
            return None
    else:
        return None
    if (folds, physical) != (1, 32) or not 0 < depth <= 16384 or depth % 64:
        return None
    if ((rows == 1) != (product.kernel == stacked.PRODUCT)
            or (rows == 1 and calls != 1) or (rows > 1 and calls != 3)
            or pitch != planes * n or w.size != depth * pitch or scales.size != planes * SCALE
            or (w.owner, w.allocation, w.offset + w.size) != (scales.owner, scales.allocation, scales.offset)
            or target.size != rows * n * 4):
        return None
    return Projection(index, product, reduction, replace(w, size=w.size + scales.size), rows, planes, terms)


def _groups(pairs, panels, sources, layouts):
    covered = 0
    for index, first in pairs.items():
        if index < covered:
            continue
        group = (first, pairs.get(index + 2), pairs.get(index + 4))
        if any(p is None for p in group):
            continue
        widths = tuple(p.reduction.arguments[4] for p in group)
        depth = first.product.arguments[-2]
        if any((p.product.kernel, p.product.owner, p.product.arguments[:2], p.reduction.arguments[1],
                p.rows, p.planes, p.terms, p.product.arguments[-2]) !=
               (first.product.kernel, first.product.owner, first.product.arguments[:2], first.reduction.arguments[1],
                first.rows, first.planes, first.terms, depth) for p in group):
            continue
        if (any(n <= 0 or n % 32 for n in widths) or first.planes * sum(widths) > 131072
                or first.planes * sum(widths) * depth > 0x7fffffff):
            continue
        members = tuple(p.weight for p in group)
        if (len(set(members)) != 3 or any(w not in panels or w in layouts or isinstance(sources[w], SplitWeight)
                                         or panels[w].shape != PanelShape(n, depth)
                                         for w, n in zip(members, widths, strict=True))):
            continue
        targets = [p.reduction.arguments[3] for p in group]
        if any(overlaps(x, y) for i, x in enumerate(targets) for y in targets[:i]):
            continue
        operands = [v for p in group for v in (*p.product.arguments[:4], *p.reduction.arguments[:3])]
        if any(overlaps(target, operand) for target in targets for operand in operands):
            continue
        yield members, group
        covered = index + 6


def _key(view):
    return view.owner, view.allocation


def _align(value):
    return (value + SCALE - 1) & -SCALE


def transform(steps, capacities, weights, packing, layouts):
    """Lower only groups whose constants and old product workspaces are private."""
    caps = dict(capacities)
    sources = {w.view: w for w in weights}
    panels = {p.source: p for p in packing}
    require(len(sources) == len(weights) and len(panels) == len(packing)
            and panels.keys() <= sources.keys() and all(p.source == p.destination for p in packing),
            "merged weight admission requires exclusive matrix constants")
    by_arena = defaultdict(list)
    for view in sources:
        check_view(view, capacities, alignment=SCALE)
        by_arena[_key(view)].append(view)
    starts = {}
    for key, views in by_arena.items():
        views.sort(key=lambda v: v.offset)
        require(not any(overlaps(a, b) for a, b in zip(views, views[1:])), "overlapping immutable views")
        starts[key] = [v.offset for v in views]

    def containing(view):
        key = _key(view)
        if key not in starts:
            return None
        i = bisect_right(starts[key], view.offset) - 1
        require(i >= 0, "view precedes immutable data")
        parent = by_arena[key][i]
        require(view.offset + view.size <= parent.offset + parent.size, "view straddles immutable data")
        return parent

    candidates, refs = defaultdict(list), defaultdict(set)
    unsafe_scratch = set()
    scratch_slots = {_key(cmd.arguments[3]) for step in steps for cmd in step.commands
                     if isinstance(cmd, Launch) and cmd.kernel in (stacked.PRODUCT, wide.PRODUCT)}
    # A private old product slot can contain different-sized successive
    # products. Admit an output write and its matching consumer only.
    for phase, step in enumerate(steps):
        paired = tuple((i, a, b) for i, (a, b) in enumerate(zip(step.commands, step.commands[1:]))
                       if _work_pair(a, b))
        pairs = {i: p for i, a, b in paired
                 if (p := _pair(i, a, b)) is not None}
        for members, group in _groups(pairs, panels, sources, layouts):
            candidates[members].append((phase, group))
        allowed = {(i, 3) for i, _, _ in paired} | {(i + 1, 0) for i, _, _ in paired}
        accesses = [(-1, v) for v in step.io.values()]
        for index, command in enumerate(step.commands):
            accesses.extend((index, view) for view in interval_views(command))
        for index, view in accesses:
            parent = containing(view)
            if parent is not None:
                require(index >= 0 and not isinstance(step.commands[index], Copy), "mutable constant or copy")
                refs[parent].add((phase, index, view))
        unsafe_scratch.update(_key(v) for v in step.io.values() if _key(v) in scratch_slots)
        for index, cmd in enumerate(step.commands):
            if isinstance(cmd, Launch):
                unsafe_scratch.update(_key(v) for i, v in enumerate(cmd.arguments) if isinstance(v, View)
                                      and _key(v) in scratch_slots and (index, i) not in allowed)
            elif isinstance(cmd, Copy):
                unsafe_scratch.update(_key(v) for v in (cmd.source, cmd.destination) if _key(v) in scratch_slots)

    selected = {}
    for members, occurrences in candidates.items():
        expected = defaultdict(set)
        for phase, group in occurrences:
            for p in group:
                expected[p.weight].update(((phase, p.index, p.product.arguments[2]),
                                           (phase, p.index + 1, p.reduction.arguments[2])))
        if any(refs[w] != expected[w] for w in members):
            continue
        if any(_key(p.product.arguments[3]) in unsafe_scratch for _, group in occurrences for p in group):
            continue
        selected[members] = occurrences
    require(selected, "no exclusive projection triples")
    removed = {w for members in selected for w in members}
    relocated = {}
    for key, views in by_arena.items():
        if removed.isdisjoint(views):
            relocated.update((v, v) for v in views)
            continue
        offset = 0
        for v in views:
            if v not in removed:
                relocated[v] = replace(v, offset=offset)
                offset = _align(offset + v.size)
        if offset:
            caps[key] = offset
        else:
            del caps[key]

    def relocate(view):
        if not isinstance(view, View):
            return view
        parent = containing(view)
        if parent is None:
            return view
        target = relocated[parent]
        return replace(view, allocation=target.allocation, offset=target.offset + view.offset - parent.offset)

    next_slot = max(slot for _, slot in capacities) + 1
    scratch = next_slot
    next_slot += 1
    arena = {}
    new_weights = [replace(w, view=relocated[w.view]) for w in weights if w.view not in removed]
    new_packing = [replace(p, source=relocated[p.source], destination=relocated[p.destination])
                   for p in packing if p.source not in removed]
    edited, skip = {}, set()
    for members, occurrences in selected.items():
        _, origin = occurrences[0]
        pd, planes = origin[0].product.owner, origin[0].planes
        widths = tuple(p.reduction.arguments[4] for p in origin)
        depth = origin[0].product.arguments[-2]
        size = sum(v.size for v in members)
        slot, offset = arena.get(pd, (next_slot, 0))
        if pd not in arena or offset + size > APERTURE:
            slot, offset = next_slot, 0
            next_slot += 1
        weight = View(pd, slot, offset, size)
        arena[pd] = slot, offset + size
        caps[pd, slot] = offset + size
        position = offset
        split_at = offset + sum(widths) * depth * planes
        parts = []
        for i, w in enumerate(members):
            shape = panels[w].shape
            codes = replace(weight, offset=position, size=shape.outputs * depth * planes)
            scales = replace(weight, offset=split_at + i * SCALE * planes, size=SCALE * planes)
            parts.append(Member(sources[w].file_offset, shape, codes, scales))
            position += codes.size
        new_weights.append(MergedWeight(parts[0].file_offset, weight, planes, tuple(parts)))
        codes = replace(weight, size=split_at - offset)
        for phase, group in occurrences:
            p = group[0]
            require(p.planes == planes, "different precision across calls")
            a, unit, _, _, _, folds, physical, _, depth, calls = p.product.arguments
            width = planes * sum(widths)
            out = View(pd, scratch, 0, calls * (SCALE + 4 * physical * width))
            caps[pd, scratch] = max(caps.get((pd, scratch), 0), out.size)
            product = replace(p.product, arguments=(a, unit, codes, out, planes, folds, physical, width, depth, calls))
            bits = replace(out, offset=calls * SCALE, size=out.size - calls * SCALE)
            targets = tuple(entry.reduction.arguments[3] for entry in group)
            reduce = Launch(pd, REDUCE, (bits, p.reduction.arguments[1], *(part.scales for part in parts),
                                         *targets, p.rows, planes, p.terms, *widths))
            edited[phase, p.index] = (product, reduce)
            skip.update((phase, i) for i in range(p.index + 1, p.index + 6))

    result = []
    for phase, step in enumerate(steps):
        commands = []
        for index, command in enumerate(step.commands):
            pos = phase, index
            if pos in edited:
                commands.extend(edited[pos])
            elif pos not in skip:
                if isinstance(command, Launch):
                    command = replace(command, arguments=tuple(map(relocate, command.arguments)))
                commands.append(command)
        for cmd in commands:
            if isinstance(cmd, Launch):
                check_launch(cmd, cmd.kernel, caps)
        result.append(replace(step, commands=tuple(commands)))
    require(sum(w.view.size for w in new_weights) == sum(w.view.size for w in weights), "weight payload changed")
    updated_layouts = {relocate(view): replace(layout, data=relocate(layout.data)) for view, layout in layouts.items()}
    return tuple(result), caps, tuple(new_weights), tuple(new_packing), updated_layouts


def upload_weights(native, source, weights, codec, limit):
    merged = tuple(w for w in weights if isinstance(w, MergedWeight))
    if merged:
        require(codec is not None and codec.planes == 3 and type(limit) is int and limit > 0,
                "merged group has no matching independent plane packer")
    packers = {}
    for weight in merged:
        if weight.planes not in packers:
            pack = codec.pack if weight.planes == 3 else native.lib.kl1m_pack
            pack.argtypes, pack.restype = codec.pack.argtypes, codec.pack.restype
            packers[weight.planes] = pack
        for member in weight.members:
            source.seek(member.file_offset)
            raw = source.read(member.shape.bytes)
            packed = c.create_string_buffer(member.codes.size + member.scales.size)
            require(len(raw) == member.shape.bytes, "truncated merged member")
            rc = packers[weight.planes](raw, len(raw), member.shape.outputs, member.shape.inputs,
                                        weight.planes, packed, c.sizeof(packed))
            require(not rc, f"merged member encoder returned {rc}")
            for view, start in ((member.codes, 0), (member.scales, member.codes.size)):
                for offset in range(0, view.size, limit):
                    span = replace(view, offset=view.offset + offset, size=min(limit, view.size - offset))
                    native.call("upload", native.session, *native.location(span), c.byref(packed, start + offset), span.size)
    return frozenset(w.view for w in merged)
