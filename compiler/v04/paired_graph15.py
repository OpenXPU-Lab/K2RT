# SPDX-License-Identifier: Apache-2.0
"""Replace complete single-row Q8_0 graph panels with resident K32 split pairs."""

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
import json
from struct import unpack_from

from tensor.kl1_flow9.contract import N_MAX

from .commands import Launch, View, check_launch, check_view, overlaps
from .paired_tiles15 import Status, compile_projection
from .packed_graph import GUARD
from .packed_math import KERNELS_COMPACT
from .split import SplitWeight


MODE = 16
SLOT_LIMIT = 32
APERTURE = (1 << 32) - 64
UPLOAD_CHUNK = 1 << 20


@dataclass(frozen=True)
class Region:
    start: int
    end: int
    guards: tuple


@dataclass(frozen=True)
class Template:
    projection: object
    regions: tuple[Region, ...]
    starts: tuple[int, ...]
    scratch: tuple[int, ...]
    constants: tuple[int, ...]
    statuses: tuple[int, ...]

    def region(self, view):
        index = bisect_right(self.starts, view.offset) - 1
        if index < 0 or view.offset + view.size > self.regions[index].end:
            raise ValueError("paired projection argument crosses guarded regions")
        return index


def shape_projection(k, n, raw, stream16=False):
    if stream16:
        from .stream16 import model_projection

        return model_projection(k, n, raw)
    return compile_projection(View(0, 0, 0, k*4), 1, 1, k, n, MODE, raw)


@lru_cache(maxsize=16)
def template(k, n, stream16=False):
    # Keep only the shape-dependent plan. The temporary weights never leave
    # this CPU process and the resulting bytes are dropped after compilation.
    projection = shape_projection(k, n, None if stream16 else bytes(n * (k//32) * 34), stream16)
    guards = projection.guards
    boundaries = [i for i, (_, pattern) in enumerate(guards) if pattern == GUARD]
    if len(boundaries) % 2 or len(boundaries) == 0:
        raise ValueError("invalid paired projection guard layout")
    regions = tuple(Region(guards[first][0].offset, guards[last][0].offset + len(GUARD),
                           guards[first:last+1])
                    for first, last in zip(boundaries[::2], boundaries[1::2], strict=True))
    starts = tuple(region.start for region in regions)
    bare = Template(replace(projection, initial=b""), regions, starts, (), (), ())
    weight_kernels = KERNELS_COMPACT
    if stream16:
        from .stream16 import PRODUCT

        weight_kernels = (PRODUCT,)
    constants = {bare.region(v) for cmd in projection.commands if cmd.kernel in weight_kernels
                 for v in cmd.arguments[1:3]}
    statuses = {bare.region(status.view) for status in projection.status}
    if constants & statuses or projection.row_stride != n:
        raise ValueError("paired projection requires separate constants and exact physical N")
    scratch = set(range(len(regions))) - constants - statuses
    return replace(bare, scratch=tuple(sorted(scratch)), constants=tuple(sorted(constants)),
                   statuses=tuple(sorted(statuses)))


@dataclass(frozen=True)
class Constant:
    owner: int
    k: int
    n: int
    fragments: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class Upload:
    view: View
    constant: Constant


@dataclass(frozen=True)
class Plan:
    steps: tuple
    capacities: dict
    fixed: tuple[tuple[View, bytes], ...]
    constants: tuple[Upload, ...]
    guards: tuple[tuple[View, bytes], ...]
    status_views: tuple[View, ...]
    status_steps: tuple[tuple[Status, ...], ...]
    inventory: tuple[dict, ...]
    digest: str
    stream16: bool = False

    def summary(self):
        result = dict(uploaded_bytes=sum(view.size for view, _ in self.fixed) +
                    sum(item.view.size for item in self.constants),
                    status_download_bytes=sum(view.size for view in self.status_views),
                    guards_download_bytes=sum(view.size for view, _ in self.guards),
                    added_arenas=[dict(pd=view.owner, slot=view.allocation,
                                      bytes=self.capacities[view.owner, view.allocation])
                                  for view, _ in self.fixed],
                    expected=list(self.inventory), sha256=self.digest)
        if self.stream16:
            result["stream16_shapes"] = sorted({(upload.constant.k, upload.constant.n) for upload in self.constants})
        return result

    def upload(self, native, model):
        total = 0

        def transfer(view, payload):
            for start in range(0, view.size, UPLOAD_CHUNK):
                chunk = payload[start:start+UPLOAD_CHUNK]
                native.upload(replace(view, offset=view.offset+start, size=len(chunk)), chunk)

        for view, payload in self.fixed:
            transfer(view, payload)
            total += view.size
        for item in self.constants:
            constant = item.constant
            blocks = []
            for offset, size in constant.fragments:
                model.seek(offset)
                raw = model.read(size)
                if len(raw) != size:
                    raise ValueError("truncated paired graph Q8_0 weight span")
                blocks.append(raw)
            shape = template(constant.k, constant.n, self.stream16)
            packed = shape_projection(constant.k, constant.n, b"".join(blocks), self.stream16)
            payload = b"".join(packed.initial[shape.regions[i].start:shape.regions[i].end]
                               for i in shape.constants)
            if len(payload) != item.view.size:
                raise ValueError("live packed extent differs from shape-only plan")
            transfer(item.view, payload)
            total += item.view.size
        return total

    def check(self, native, step_index=None):
        if step_index is None:
            active = {statuses for statuses in self.status_steps if statuses}
            if len(active) > 1:
                raise ValueError("paired graph status layout requires the completed step index")
            statuses = next(iter(active), ())
        else:
            if type(step_index) is not int or not 0 <= step_index < len(self.steps):
                raise ValueError("invalid completed paired graph step")
            statuses = self.status_steps[step_index]
        active_owners = {status.view.owner for status in statuses}
        slabs = {view.owner: (view, native.download(view)) for view in self.status_views
                 if view.owner in active_owners}
        for view, raw in slabs.values():
            if len(raw) != view.size:
                raise ValueError("truncated paired graph status download")
        for status in statuses:
            slab, raw = slabs[status.view.owner]
            begin = status.view.offset - slab.offset
            if not 0 <= begin <= len(raw)-status.view.size:
                raise ValueError("paired graph status exceeds its slab")
            if any(unpack_from("<I", raw, begin+offset)[0] for offset in status.error_offsets):
                raise ValueError("paired graph PACK or ADD status")
        return sum(len(raw) for _, raw in slabs.values())

    def check_guards(self, native):
        total = 0
        for view, pattern in self.guards:
            if native.download(view) != pattern:
                raise ValueError("paired graph allocation guard")
            total += view.size
        return total


def file_fragment(weight, panel):
    row_bytes = panel.shape.inputs//32*34
    n = panel.shape.outputs
    if isinstance(weight, SplitWeight):
        if (weight.full_shape.inputs != panel.shape.inputs or weight.outputs != n
                or not 0 <= weight.first_output <= weight.full_shape.outputs - n):
            return None
        offset = weight.file_offset + weight.first_output * row_bytes
    elif hasattr(weight, "fragments") or hasattr(weight, "members"):
        return None
    else:
        offset = weight.file_offset
    if type(offset) is not int or offset < 0:
        return None
    return offset, n * row_bytes


def panels_by_start(packing, weights, capacities):
    lookup = {w.view: w for w in weights}
    if len(lookup) != len(weights):
        raise ValueError("duplicate paired graph source weight")
    locations = {}
    for panel in packing:
        start = (panel.destination.owner, panel.destination.allocation, panel.destination.offset)
        if start in locations:
            raise ValueError("duplicate paired graph packed start")
        check_view(panel.destination, capacities, alignment=64)
        weight = lookup.get(panel.source)
        if weight is not None:
            locations[start] = panel, weight
    return locations


def eligible_output(output, io, all_panels):
    for view in io.values():
        if not overlaps(output, view):
            continue
        if not (all_panels and view.offset <= output.offset
                and output.offset + output.size <= view.offset + view.size):
            return False
    return True


def candidate(command, kernels, io, locations, capacities, all_panels):
    if not isinstance(command, Launch) or command.kernel not in kernels:
        return None
    w, x, y, n, k, t, pitch = command.arguments
    # At T=1 the original output extent is independent of the next row's pitch.
    if (t != 1 or pitch < n or k < 2048 or n < 128 or n % 128 or k % 128
            or (not all_panels and (pitch != n or not 2048 <= n <= 6144))
            or x.size != k*4 or y.size != n*4 or w.size != n*(k//32)*34
            or overlaps(x, y) or overlaps(w, y) or not eligible_output(y, io, all_panels)):
        return None
    check_launch(command, command.kernel, capacities)
    fragments = []
    position = w.offset
    while position < w.offset + w.size:
        located = locations.get((w.owner, w.allocation, position))
        if located is None and all_panels:
            located = next(((panel, weight) for panel, weight in locations.values()
                            if (panel.destination.owner, panel.destination.allocation) == (w.owner, w.allocation)
                            and panel.destination.offset <= position < panel.destination.offset + panel.destination.size),
                           None)
        if located is None:
            return None
        panel, weight = located
        view = panel.destination
        start = position - view.offset
        extent = min(view.size - start, w.offset+w.size-position)
        group_bytes = 32 * (k//32) * 34
        if (panel.shape.inputs != k or view.size != panel.shape.bytes or panel.source.size != view.size
                or start % group_bytes or extent <= 0 or extent % group_bytes
                or (not all_panels and extent != view.size)):
            return None
        fragment = file_fragment(weight, panel)
        if fragment is None or fragment[1] != view.size:
            return None
        fragments.append((fragment[0] + start, extent))
        position += extent
    return Constant(command.owner, k, n, tuple(fragments))


def bounded_parts(constant):
    """Keep existing small projections intact and stream wider N in N128-aligned tiles."""
    if constant.n <= 6144:
        yield constant, 0
        return
    row_bytes = constant.k//32*34
    fragments = iter(constant.fragments)
    offset, available = next(fragments)
    for column in range(0, constant.n, N_MAX):
        n = min(N_MAX, constant.n-column)
        missing = n*row_bytes
        fitted = []
        while missing:
            if not available:
                offset, available = next(fragments)
            size = min(available, missing)
            fitted.append((offset, size))
            offset += size
            available -= size
            missing -= size
        yield replace(constant, n=n, fragments=tuple(fitted)), column


def shape_guard_data(region):
    payload = bytearray(b"\xa5" * (region.end-region.start))
    for guard, pattern in region.guards:
        start = guard.offset-region.start
        payload[start:start+guard.size] = pattern
    return payload


class Arena:
    def __init__(self, owner, slot):
        self.owner = owner
        self.slot = slot
        self.cursor = 0
        self.guards = []
        self.fixed = bytearray()

    def reserve(self, shape, regions, *, fixed=False):
        offsets = {}
        start = self.cursor
        for i in regions:
            region = shape.regions[i]
            offsets[i] = self.cursor
            self.guards.extend((self.view(self.cursor+guard.offset-region.start, guard.size), data)
                               for guard, data in region.guards)
            self.cursor += region.end-region.start
            if fixed:
                self.fixed.extend(shape_guard_data(region))
        return offsets, self.view(start, self.cursor-start)

    def view(self, start, size):
        return View(self.owner, self.slot, start, size)


def build_arena(owner, slot, constants, status_keys, stream16):
    arena = Arena(owner, slot)
    scratch = {shape: arena.reserve(template(*shape, stream16), template(*shape, stream16).scratch, fixed=True)[0]
               for shape in dict.fromkeys((c.k, c.n) for c in constants)}
    status_at = arena.cursor
    status = {key: arena.reserve(template(*key[1:], stream16), template(*key[1:], stream16).statuses, fixed=True)[0]
              for key in status_keys}
    status_view = arena.view(status_at, arena.cursor-status_at)
    immutable, uploads = {}, []
    for constant in constants:
        shape = template(constant.k, constant.n, stream16)
        immutable[constant], view = arena.reserve(shape, shape.constants)
        uploads.append(Upload(view, constant))
    if arena.cursor > APERTURE:
        raise ValueError("paired graph arena exceeds one GM aperture")
    return arena, scratch, status, status_view, immutable, uploads


def bind_pair(command, constant, ordinal, layout, capacities, column, stream16, encoder=None):
    arena, scratch, statuses, _, immutable, _ = layout
    shape = template(constant.k, constant.n, stream16)
    offsets = scratch[constant.k, constant.n] | immutable[constant]
    operations = shape.projection.commands
    source, original_destination = command.arguments[1:3]
    borrowed = {}
    if encoder is None:
        offsets |= statuses[ordinal, constant.k, constant.n]
    else:
        pack, *operations = operations
        if (not stream16 or ordinal is not None or encoder.owner != arena.owner or encoder.kernel != pack.kernel
                or encoder.arguments[0] != source or encoder.arguments[3] != pack.arguments[3]):
            raise ValueError("paired graph activation encoder identity")
        for local, shared in zip(pack.arguments[1:3], encoder.arguments[1:3], strict=True):
            if local.size != shared.size or shared.owner != arena.owner or shared.allocation != arena.slot:
                raise ValueError("paired graph activation encoder extent")
            borrowed[local] = shared
    if not 0 <= column*4 <= original_destination.size-constant.n*4:
        raise ValueError("paired graph partition exceeds the original output")
    destination = replace(original_destination, offset=original_destination.offset+column*4, size=constant.n*4)
    out = shape.projection.output
    output_index = shape.region(out)

    def relocate(view):
        if not isinstance(view, View):
            return view
        if view in borrowed:
            return borrowed[view]
        if view.allocation == 0:
            return replace(source, offset=source.offset+view.offset, size=view.size)
        key = shape.region(view)
        if key == output_index:
            return replace(destination, offset=destination.offset+view.offset-out.offset, size=view.size)
        return arena.view(offsets[key] + view.offset-shape.regions[key].start, view.size)

    launches = tuple(replace(launch, owner=arena.owner, arguments=tuple(map(relocate, launch.arguments)))
                     for launch in operations)
    for launch in launches:
        check_launch(launch, launch.kernel, capacities)
    states = () if encoder is not None else tuple(Status(relocate(status.view), status.error_offsets)
                                                  for status in shape.projection.status)
    return launches, states


def lower(steps, capacities, weights, packing, simd, *, all_panels=False, preserve_first=True, stream16=False,
          stream16_reuse=False):
    """Rewrite eligible single-row steps without loading weights.

    By default the initial graph keeps the original representation. For a
    standalone projection program pass preserve_first=False and validate
    statuses on the initial step too.
    """
    if any(type(option) is not bool for option in (all_panels, preserve_first, stream16, stream16_reuse)):
        raise ValueError("paired scheduling flags must be booleans")
    if stream16_reuse and not stream16:
        raise ValueError("activation reuse requires stream16")
    steps = tuple(steps)
    capacities = dict(capacities)
    locations = panels_by_start(packing, weights, capacities)
    selections, constants, statuses = [], defaultdict(dict), defaultdict(dict)
    for step_index, step in enumerate(steps):
        chosen = {}
        ordinals = Counter()
        inputs = {}
        if (step_index or not preserve_first) and step.tokens == 1:
            for i, command in enumerate(step.commands):
                constant = candidate(command, simd.KERNELS, step.io, locations, capacities, all_panels)
                if constant is None or (stream16 and constant.k not in (2048, 6144)):
                    inputs.clear()
                    continue
                pd = constant.owner
                parts = []
                source = command.arguments[1]
                for part, column in bounded_parts(constant):
                    constants[pd][part] = None
                    ordinal = None
                    if not stream16_reuse or inputs.get(pd) != (source, part.k):
                        ordinal = ordinals[pd]
                        ordinals[pd] += 1
                        statuses[pd][ordinal, part.k, part.n] = None
                        inputs[pd] = source, part.k
                    parts.append((part, ordinal, column))
                chosen[i] = tuple(parts)
        selections.append(chosen)

    layouts = {}
    for pd in sorted(constants):
        used = [slot for owner, slot in capacities if owner == pd]
        if len(used) >= SLOT_LIMIT:
            raise ValueError("paired graph exceeds provider data allocation limit")
        slot = max(used) + 1
        layout = build_arena(pd, slot, constants[pd], statuses[pd], stream16)
        capacities[pd, slot] = layout[0].cursor
        layouts[pd] = layout

    outputs, state, inventory, identity = [], [], [], []
    for step, selected in zip(steps, selections, strict=True):
        commands, check, replaced = [], [], Counter()
        step_identity = []
        paired, tiles, reused = Counter(), Counter(), Counter()
        encoders = {}
        for i, command in enumerate(step.commands):
            if i not in selected:
                commands.append(command)
                encoders.clear()
                continue
            replaced[command.owner] += 1
            for constant, ordinal, column in selected[i]:
                pd = constant.owner
                encoder = encoders[pd] if ordinal is None else None
                launches, states = bind_pair(command, constant, ordinal, layouts[pd], capacities, column,
                                             stream16, encoder)
                if stream16_reuse:
                    if encoder is None:
                        encoders[pd] = launches[0]
                    else:
                        reused[pd] += 1
                commands.extend(launches)
                check.extend(states)
                paired[command.owner] += len(launches)
                tiles[command.owner] += 1
                entry = (i, ordinal, constant.owner, constant.k, constant.n, constant.fragments)
                step_identity.append((*entry, column) if all_panels else entry)
        outputs.append(replace(step, commands=tuple(commands)) if selected else step)
        state.append(tuple(check))
        inventory.append(dict(replaced=[replaced[pd] for pd in (0, 1)],
                              paired_launches=[paired[pd] for pd in (0, 1)],
                              physical_launches=[sum((cmd.arguments[-1] if cmd.kernel.symbol == "xdnn_i8_products"
                                                      else 1) for cmd in commands
                                                     if isinstance(cmd, Launch) and cmd.owner == pd) for pd in (0, 1)]))
        if all_panels:
            inventory[-1]["paired_parts"] = [tiles[pd] for pd in (0, 1)]
        if stream16_reuse:
            inventory[-1]["stream16_reused_packs"] = [reused[pd] for pd in (0, 1)]
        identity.append(step_identity)
    fixed = tuple((a.view(0, len(a.fixed)), bytes(a.fixed)) for a, *_ in layouts.values())
    guards = tuple(guard for a, *_ in layouts.values() for guard in a.guards)
    transfers = tuple(upload for *_, group in layouts.values() for upload in group)
    status_views = tuple(layout[3] for layout in layouts.values())
    identity_inputs = [identity, [[*key, size] for key, size in sorted(capacities.items())],
                       [list(row["physical_launches"]) for row in inventory]]
    if stream16:
        identity_inputs.append("stream16")
    if stream16_reuse:
        identity_inputs.append("stream16-reuse")
    seal = sha256(json.dumps(identity_inputs,
                             separators=(",", ":")).encode()).hexdigest()
    return Plan(tuple(outputs), capacities, fixed, transfers, guards, status_views, tuple(state), tuple(inventory),
                seal, stream16)
