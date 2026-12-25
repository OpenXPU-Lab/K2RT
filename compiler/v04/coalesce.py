"""Join independent adjacent projections on a single admitted matrix domain."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace

from . import matrix
from .commands import Copy, Launch, View, Wait, check_launch, check_view, overlaps
from .q8_panel import Packing, PanelShape


VIRTUAL_START = 1 << 63
ALIGNMENT = 64
APERTURE = 0xf0000000


@dataclass(frozen=True)
class JoinedWeight:
    file_offset: int
    view: View
    fragments: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class JoinedProjection:
    weight: JoinedWeight
    output: View
    targets: tuple[tuple[View, int], ...]
    rows: int
    width: int


class WeightSource:
    """Expose virtual ranges only to the existing sequential matrix packer."""

    def __init__(self, source, groups):
        self.source = source
        self.groups = groups
        self.active = None
        self.position = 0

    def seek(self, start):
        self.active = None
        if start < VIRTUAL_START:
            return self.source.seek(start)
        if start not in self.groups:
            raise ValueError("unrecognized joined weight source")
        self.active = self.groups[start]
        self.position = 0
        return start

    def read(self, size):
        if self.active is None:
            return self.source.read(size)
        if size < 0:
            raise ValueError("joined weight reads require an explicit size")
        offset = self.position
        chunks = []
        for start, length in self.active:
            if not size:
                break
            if offset >= length:
                offset -= length
                continue
            count = min(size, length - offset)
            self.source.seek(start + offset)
            data = self.source.read(count)
            if len(data) != count:
                raise ValueError("truncated joined GGUF fragment")
            chunks.append(data)
            self.position += count
            size -= count
            offset = 0
        return b"".join(chunks)


def weight_source(source, weights):
    """Use as the source argument of upload_weights for a coalesced graph."""
    groups = {weight.file_offset: weight.fragments for weight in weights if isinstance(weight, JoinedWeight)}
    return WeightSource(source, groups) if groups else source


def interval_views(command):
    if isinstance(command, Launch):
        return (v for v in command.arguments if isinstance(v, View))
    if isinstance(command, Copy):
        return command.source, command.destination
    return ()


def tight_projection(command, panels, kernels, constants):
    if not isinstance(command, Launch) or command.kernel not in kernels or len(command.arguments) != 7:
        return False
    w, x, y, n, k, rows, pitch = command.arguments
    return (all(isinstance(v, View) for v in (w, x, y)) and all(type(v) is int for v in (n, k, rows, pitch)) and
            w in panels and panels[w].shape == PanelShape(n, k) and n > 0 and n % 32 == 0 and
            k > 0 and k % 128 == 0 and 1 <= rows <= 32 and pitch == n and
            x.size == rows * k * 4 and y.size == rows * n * 4 and
            (x.owner, x.allocation) not in constants and (y.owner, y.allocation) not in constants and not overlaps(x, y))


def candidates(step, panels, kernels, constants, capacity, max_width):
    current = []
    width = 0
    operation = 0
    for command_index, command in enumerate(step.commands):
        if tight_projection(command, panels, kernels, constants):
            w, x, y, n, k, rows, _ = command.arguments
            check_launch(command, command.kernel, capacity)
            if current:
                first, previous = current[0][1], current[-1][1]
                past = previous.arguments[2]
                compatible = (first.kernel == command.kernel and first.owner == command.owner and
                              first.arguments[1] == x and first.arguments[4:6] == (k, rows) and width + n <= max_width and
                              (past.owner, past.allocation, past.offset + past.size) == (y.owner, y.allocation, y.offset) and
                              all(entry.arguments[0] != w for _, entry in current))
                if not compatible:
                    if len(current) > 1:
                        yield tuple(current)
                    current, width = [], 0
            current.append((command_index, command))
            width += n
        elif current:
            if len(current) > 1:
                yield tuple(current)
            current, width = [], 0
        if isinstance(command, (Launch, Copy)):
            if operation in step.layers and current:
                if len(current) > 1:
                    yield tuple(current)
                current, width = [], 0
            operation += 1
    if len(current) > 1:
        yield tuple(current)


def source_fragments(members, sources):
    fragments = tuple((sources[view].file_offset, view.size) for view in members)
    if any(type(off) is not int or off < 0 or off + size >= VIRTUAL_START for off, size in fragments):
        return ()
    ordered = sorted(fragments)
    if any(off + size > following for (off, size), (following, _) in zip(ordered, ordered[1:])):
        return ()
    return fragments


def plan_groups(steps, caps, weights, packing, kernels, max_width):
    sources = {w.view: w for w in weights}
    panels = {p.destination: p for p in packing}
    matrix.require(len(sources) == len(weights) and len(panels) == len(packing) and
                   all(p.source == p.destination and p.source in sources for p in packing), "exclusive packed constants required")
    constants = {(v.owner, v.allocation) for v in sources}
    for key in constants:
        ordered = sorted((v for v in sources if (v.owner, v.allocation) == key), key=lambda v: v.offset)
        matrix.require(not any(overlaps(a, b) for a, b in zip(ordered, ordered[1:])), "overlapping weight spans")
        for view in ordered:
            check_view(view, caps, alignment=ALIGNMENT)
    matrix.require(not any((v.owner, v.allocation) in constants for step in steps for v in step.io.values()),
                   "immutable arena contains graph IO")

    occurrences = Counter()
    for step in steps:
        for command in step.commands:
            for view in interval_views(command):
                if (view.owner, view.allocation) in constants:
                    matrix.require(view in sources, "partial or unknown constant alias")
                    occurrences[view] += 1
    schedule = [tuple(candidates(step, panels, kernels, constants, caps, max_width)) for step in steps]
    selected = Counter(tuple(command.arguments[0] for _, command in group) for groups in schedule for group in groups)
    joined = {}
    new_caps = dict(caps)
    owner = next(iter(caps))[0]
    slot = max(allocation for _, allocation in caps) + 1
    position, virtual = 0, VIRTUAL_START
    for members, count in selected.items():
        if any(occurrences[view] != count for view in members):
            continue
        fragments = source_fragments(members, sources)
        if not fragments:
            continue
        shape = PanelShape(sum(panels[v].shape.outputs for v in members), panels[members[0]].shape.inputs)
        matrix.require(sum(size for _, size in fragments) == shape.bytes, "joined panel byte span mismatch")
        if 2 * (shape.outputs * shape.inputs + ALIGNMENT) > APERTURE:
            continue
        if position + shape.bytes > APERTURE:
            slot += 1
            position = 0
        view = View(owner, slot, position, shape.bytes)
        joined[members] = JoinedWeight(virtual, view, fragments), Packing(view, view, shape)
        position = (position + shape.bytes + ALIGNMENT - 1) & -ALIGNMENT
        new_caps[owner, slot] = position
        virtual += shape.bytes

    replaced = {member for members in joined for member in members}
    retained = tuple(w for w in weights if w.view not in replaced)
    retained_arenas = {(w.view.owner, w.view.allocation) for w in retained}
    for key in constants - retained_arenas:
        del new_caps[key]
    new_packing = tuple(p for p in packing if p.source not in replaced) + tuple(p for _, p in joined.values())
    new_weights = retained + tuple(w for w, _ in joined.values())
    matrix.require(sum(w.view.size for w in weights) == sum(w.view.size for w in new_weights), "weight payload drift")
    return schedule, joined, new_caps, new_weights, new_packing


def replace_projections(step, candidates, joined, capacity):
    substitutions = {}
    for group in candidates:
        members = tuple(command.arguments[0] for _, command in group)
        if members not in joined:
            continue
        weight, packing = joined[members]
        first = group[0][1]
        rows = first.arguments[5]
        width, k = packing.shape.outputs, packing.shape.inputs
        targets = tuple((command.arguments[2], command.arguments[3]) for _, command in group)
        output = replace(targets[0][0], size=rows * width * 4)
        fused = replace(first, arguments=(weight.view, first.arguments[1], output, width, k, rows, width))
        check_launch(fused, fused.kernel, capacity)
        substitutions[group[0][0]] = (len(group), fused, JoinedProjection(weight, output, targets, rows, width))
    commands, projections = [], []
    cursor = 0
    while cursor < len(step.commands):
        replacement = substitutions.get(cursor)
        if replacement:
            count, command, projection = replacement
            projections.append(projection)
            cursor += count
        else:
            command = step.commands[cursor]
            cursor += 1
        commands.append(command)
    return replace(step, commands=tuple(commands)), tuple(projections)


def split_sum(command, projection, capacity):
    matrix.require(isinstance(command, Launch) and command.kernel == matrix.SUM, "joined FC lacks immediate reconstruction")
    *partials, y, rows, width, partial_pitch, output_pitch, terms = command.arguments
    matrix.require((y, rows, width, partial_pitch, output_pitch, terms) ==
                   (projection.output, projection.rows, projection.width, projection.width, projection.width, 4),
                   "joined FC reconstruction layout drift")
    if rows == 1:
        return (command,)
    column = 0
    split = []
    for target, n in projection.targets:
        span = ((rows - 1) * width + n) * 4
        matrix.require(all(column * 4 + span <= p.size for p in partials), "joined partial span exceeds FC output")
        views = [replace(p, offset=p.offset + column * 4, size=span) for p in partials]
        launch = replace(command, arguments=(*views, target, rows, n, width, n, terms))
        check_launch(launch, launch.kernel, capacity)
        split.append(launch)
        column += n
    matrix.require(column == width, "joined reconstruction column coverage drift")
    return tuple(split)


def restore_outputs(step, projections, locations, capacity):
    expected = defaultdict(deque)
    for projection in projections:
        address = locations[projection.weight.file_offset]
        expected[address].append(projection)
    commands = []
    lowered = iter(step.commands)
    hits = 0
    for command in lowered:
        commands.append(command)
        if isinstance(command, Launch) and command.kernel == matrix.FC and command.arguments[2] in expected:
            pending = expected[command.arguments[2]]
            matrix.require(bool(pending), "too many joined FC operations")
            commands.extend(split_sum(next(lowered, None), pending.popleft(), capacity))
            hits += 1
    matrix.require(hits == len(projections), "joined FC coverage drift")
    return replace(step, commands=tuple(commands))


def compile(steps, caps, weights, packing, kernels, terms, *, short=True, reuse=True,
            allow_changed_weight_scale=False, max_width=12288):
    """Replace compile_matrix after simd_steps for the explicit cluster route.

    The current SDK passes one pair of weight maxima for each entire FC.
    Combining weight rows can change those maxima and the quantization error.
    Keep this route behind an independent numerical validation contract.
    """
    matrix.require(terms == 4 and allow_changed_weight_scale is True, "joined FC requires the explicit four-term precision contract")
    matrix.require(type(max_width) is int and 32 <= max_width <= 131072 and max_width % 32 == 0,
                   "invalid joined channel limit")
    owners = {pd for pd, _ in caps}
    matrix.require(steps and len(owners) == 1 and
                   all(command.owner in owners for step in steps for command in step.commands
                       if isinstance(command, (Launch, Wait))) and
                   all(v.owner in owners for step in steps for command in step.commands for v in interval_views(command)),
                   "cluster placement requires a single owner")
    schedule, joined, caps, weights, packing = plan_groups(steps, caps, weights, packing, kernels, max_width)
    if not joined:
        return matrix.compile_matrix(steps, caps, weights, packing, kernels, terms, short=short, reuse=reuse)
    prepared, recipes = zip(*(replace_projections(step, groups, joined, caps)
                              for step, groups in zip(steps, schedule, strict=True)), strict=True)
    lowered, capacity, physical_weights, packing = matrix.compile_matrix(
        prepared, caps, weights, packing, kernels, terms, short=short, reuse=reuse)
    locations = {w.file_offset: w.view for w in physical_weights if isinstance(w, JoinedWeight)}
    final = tuple(restore_outputs(step, recipe, locations, capacity)
                  for step, recipe in zip(lowered, recipes, strict=True))
    return final, capacity, physical_weights, packing
