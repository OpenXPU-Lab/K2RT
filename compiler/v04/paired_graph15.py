# SPDX-License-Identifier: Apache-2.0
"""Replace Q8_0 graph panels with resident K32 split pairs."""

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
import json
from struct import unpack_from

from tensor.kl1_flow9.contract import N_MAX

from .commands import Copy, Launch, View, check_launch, check_view, overlaps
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


def stream_depth(k, shared):
    if not shared:
        return k in (2048, 6144)
    from .stream16 import GROUP, MAX_GROUPS, SLICE_GROUPS

    depth = GROUP * SLICE_GROUPS
    return depth <= k <= GROUP * MAX_GROUPS and k % depth == 0


@lru_cache(maxsize=32)
def template(k, n, stream16=False, rows=1, multi_variant="paired", compact=False):
    # Keep only the shape-dependent plan. The temporary weights never leave
    # this CPU process and the resulting bytes are dropped after compilation.
    if rows == 1:
        projection = shape_projection(k, n, None if stream16 else bytes(n * (k//32) * 34), stream16)
    else:
        from .shared17 import multi_template

        projection = multi_template(k, n, rows, multi_variant, compact)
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
    if rows == 28:
        if compact:
            from tensor.kl1_hpc_dense_compact import chain as backend
        else:
            from tensor.kl1_hpc_dense import scaleadd as backend

        weight_kernels = (backend.PRODUCT,)
    elif rows > 1:
        from .shared17 import row_backend

        weight_kernels = (row_backend(multi_variant).PRODUCT,)
    elif stream16:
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
    shared_weights: dict | None = None
    graph20: dict | None = None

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
            if self.graph20 is not None:
                from .stream16 import GROUP, PRODUCT

                result["stream16_shapes"] = sorted({(cmd.arguments[6]*GROUP, cmd.arguments[5]) for step in self.steps
                                                    for cmd in step.commands
                                                    if isinstance(cmd, Launch) and cmd.kernel == PRODUCT})
        if self.shared_weights is not None:
            result["shared_weights"] = self.shared_weights
            result["status_download_bytes_by_step"] = [sum(v.size for v in self._status_slabs(statuses))
                                                       for statuses in self.status_steps]
        if self.graph20 is not None:
            result["graph20"] = self.graph20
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
            if self.stream16 and constant.n > 6144:
                upload_wide_stream(transfer, model, item)
                total += item.view.size
                continue
            shape = template(constant.k, constant.n, self.stream16)
            packed = shape_projection(constant.k, constant.n, read_fragments(model, constant), self.stream16)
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
        slabs = {view.owner: (view, native.download(view)) for view in self._status_slabs(statuses)}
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

    def _status_slabs(self, statuses):
        by_owner = defaultdict(list)
        for state in statuses:
            by_owner[state.view.owner].append(state.view)
        for slab in self.status_views:
            views = by_owner.get(slab.owner)
            if views:
                if self.shared_weights is not None:
                    start = min(v.offset for v in views)
                    end = max(v.offset + v.size for v in views)
                    yield replace(slab, offset=start, size=end-start)
                else:
                    yield slab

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


def candidate(command, kernels, io, locations, capacities, all_panels, *, multirow=False):
    if not isinstance(command, Launch) or command.kernel not in kernels:
        return None
    w, x, y, n, k, t, pitch = command.arguments
    if (not (t == 1 or multirow and all_panels and t > 1) or pitch < n or k < 2048 or n < 128 or n % 128 or k % 128
            or (not all_panels and (pitch != n or not 2048 <= n <= 6144))
            or x.size != t*k*4 or y.size != ((t-1)*pitch+n)*4 or w.size != n*(k//32)*34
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


def read_fragments(model, constant):
    blocks = []
    for offset, size in constant.fragments:
        model.seek(offset)
        raw = model.read(size)
        if len(raw) != size:
            raise ValueError("truncated paired graph Q8_0 weight span")
        blocks.append(raw)
    return b"".join(blocks)


def upload_wide_stream(transfer, model, upload):
    """Fill one guarded W/S pair from bounded blocks of canonical N32 columns."""
    from .stream16 import prepare_stream_weights

    constant = upload.constant
    shape = template(constant.k, constant.n, True)
    product = shape.projection.commands[-1]
    positions = []
    end = upload.view.offset
    for argument, index in zip(product.arguments[1:3], shape.constants, strict=True):
        region = shape.regions[index]
        if shape.region(argument) != index or region.end - region.start != argument.size + 2*len(GUARD):
            raise ValueError("wide Stream16 plane and guards differ from shape-only plan")
        for guard, pattern in region.guards:
            transfer(replace(upload.view, offset=end+guard.offset-region.start, size=guard.size), pattern)
        positions.append((end + argument.offset-region.start, argument.size//constant.n))
        end += region.end-region.start
    if end != upload.view.offset + upload.view.size:
        raise ValueError("wide Stream16 constant exceeds its resident extent")
    for part, column in bounded_parts(constant):
        planes = prepare_stream_weights(read_fragments(model, part), part.n, constant.k, MODE)
        if planes.physical_n != part.n:
            raise ValueError("wide Stream16 cannot pad a canonical block")
        for (start, stride), payload in zip(positions, (planes.codes, planes.scales), strict=True):
            if len(payload) != part.n*stride or column + part.n > constant.n:
                raise ValueError("wide Stream16 packed block exceeds its resident plane")
            transfer(replace(upload.view, offset=start + column*stride, size=len(payload)), payload)


def terminal_output(step, index, target):
    def exposed(view):
        return any(overlaps(view, item) and item.offset <= view.offset
                   and view.offset + view.size <= item.offset + item.size for item in step.io.values())

    return exposed(target) or any(isinstance(cmd, Copy) and cmd.source == target and exposed(cmd.destination)
                                  for cmd in step.commands[index+1:])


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

    def reserve_guarded(self, size):
        start = self.cursor
        view = self.view(start + len(GUARD), size)
        self.guards.extend((self.view(offset, len(GUARD)), GUARD)
                           for offset in (start, view.offset + size))
        self.fixed.extend(GUARD + b"\xa5"*size + GUARD)
        self.cursor += size + 2*len(GUARD)
        return view


def build_arena(owner, slot, constants, status_keys, stream16, row_shapes, multi_variant, split_bytes=0):
    arena = Arena(owner, slot)
    scratch = {}
    for k, n, rows in row_shapes:
        shape = template(k, n, stream16, rows, multi_variant, row_shapes[k, n, rows])
        scratch[k, n, rows] = arena.reserve(shape, shape.scratch, fixed=True)[0]
    if split_bytes:
        scratch["split"] = arena.reserve_guarded(split_bytes)
    status_at = arena.cursor
    status = {}
    for key in status_keys:
        _, k, n, rows = key
        shape = template(k, n, stream16, rows, multi_variant, row_shapes[k, n, rows])
        status[key] = arena.reserve(shape, shape.statuses, fixed=True)[0]
    status_view = arena.view(status_at, arena.cursor-status_at)
    immutable, uploads = {}, []
    for constant in constants:
        shape = template(constant.k, constant.n, stream16)
        immutable[constant], view = arena.reserve(shape, shape.constants)
        uploads.append(Upload(view, constant))
    if arena.cursor > APERTURE:
        raise ValueError("paired graph arena exceeds one GM aperture")
    return arena, scratch, status, status_view, immutable, uploads


def bind_pair(command, constant, ordinal, layout, capacities, column, stream16, encoder=None, multi_variant="paired",
              compact=False):
    arena, scratch, statuses, _, immutable, _ = layout
    k, n = constant.k, constant.n
    rows, pitch = command.arguments[5:7]
    shape = template(k, n, stream16, rows, multi_variant, compact)
    storage = immutable[constant]
    if rows > 1:
        single = template(k, n, stream16)
        for a, b in zip(single.constants, shape.constants, strict=True):
            prior, active = single.regions[a], shape.regions[b]
            if prior.end - prior.start != active.end - active.start:
                raise ValueError("multi-row projection uses a different constant layout")
        storage = dict(zip(shape.constants, (storage[i] for i in single.constants), strict=True))
    offsets = scratch[k, n, rows] | storage
    operations = shape.projection.commands
    source, original_destination = command.arguments[1:3]
    borrowed = {}
    if encoder is None:
        offsets |= statuses[ordinal, k, n, rows]
    else:
        pack, *operations = operations
        if (not stream16 or ordinal is not None or encoder.owner != arena.owner or encoder.kernel != pack.kernel
                or encoder.arguments[0] != source or encoder.arguments[3:] != pack.arguments[3:]):
            raise ValueError("paired graph activation encoder identity")
        for local, shared in zip(pack.arguments[1:3], encoder.arguments[1:3], strict=True):
            if local.size != shared.size or shared.owner != arena.owner or shared.allocation != arena.slot:
                raise ValueError("paired graph activation encoder extent")
            borrowed[local] = shared
    extent = ((rows-1)*pitch+n)*4
    if not 0 <= column*4 <= original_destination.size-extent:
        raise ValueError("paired graph partition exceeds the original output")
    destination = replace(original_destination, offset=original_destination.offset+column*4, size=extent)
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
            return destination if rows > 1 else replace(destination, offset=destination.offset+view.offset-out.offset, size=view.size)
        return arena.view(offsets[key] + view.offset-shape.regions[key].start, view.size)

    launches = []
    for launch in operations:
        arguments = tuple(map(relocate, launch.arguments))
        if 1 < rows < 28 and launch.arguments[4] == out:
            arguments = (*arguments[:-1], pitch)
        launch = replace(launch, owner=arena.owner, arguments=arguments)
        check_launch(launch, launch.kernel, capacities)
        launches.append(launch)
    states = () if encoder is not None else tuple(Status(relocate(status.view), status.error_offsets)
                                                  for status in shape.projection.status)
    return tuple(launches), states


def lower(steps, capacities, weights, packing, simd, *, all_panels=False, preserve_first=True, stream16=False,
          stream16_reuse=False, shared_weights=False, row_tile=None, exact_prefill=False, multi_variant="paired",
          graph20=None):
    """Rewrite eligible projection steps without loading weights.

    By default the initial graph keeps the original representation. For a
    standalone projection program pass preserve_first=False and validate
    statuses on the initial step too. Shared Stream16 weights cover the entire
    graph, including independent activation encoding for each prefill row.
    """
    if any(type(option) is not bool for option in (all_panels, preserve_first, stream16, stream16_reuse,
                                                   shared_weights, exact_prefill)):
        raise ValueError("paired scheduling flags must be booleans")
    if stream16_reuse and not stream16:
        raise ValueError("activation reuse requires stream16")
    if shared_weights and not (stream16 and all_panels):
        raise ValueError("sharing prefill weights requires complete Stream16 lowering")
    if row_tile is not None and not (shared_weights and callable(row_tile)):
        raise ValueError("a row tiling policy requires shared Stream16 weights")
    if exact_prefill and (not shared_weights or row_tile is not None):
        raise ValueError("ordered prefill requires shared Stream16 weights without paired row tiling")
    if multi_variant not in ("paired", "three") or (multi_variant == "three" and row_tile is None):
        raise ValueError("three-digit projection requires an explicit row tiling policy")
    if graph20 is not None and not (shared_weights and multi_variant == "three" and row_tile is not None):
        raise ValueError("W20 requires the shared three-digit Stream16 graph")
    graph21 = graph20 is not None and graph20.policy21 is not None
    steps = tuple(steps)
    capacities = dict(capacities)
    locations = panels_by_start(packing, weights, capacities)
    selections, constants, statuses, scratch = [], defaultdict(dict), defaultdict(dict), defaultdict(dict)
    split_bytes = Counter()
    for step_index, step in enumerate(steps):
        if multi_variant == "three" and step.tokens > 1 and step.tokens % 2:
            raise ValueError("three-digit prefill requires an even number of rows")
        chosen = {}
        ordinals = Counter()
        inputs = {}
        if shared_weights or ((step_index or not preserve_first) and step.tokens == 1):
            for i, command in enumerate(step.commands):
                constant = candidate(command, simd.KERNELS, step.io, locations, capacities, all_panels,
                                     multirow=shared_weights)
                if constant is None or (stream16 and not stream_depth(constant.k, shared_weights)):
                    if shared_weights and isinstance(command, Launch) and command.kernel in simd.KERNELS:
                        raise ValueError("projection is outside the shared Stream16 storage contract")
                    inputs.clear()
                    continue
                pd = constant.owner
                parts = []
                full_head = (graph20 is not None and graph20.m1 and constant.n > 6144 and command.arguments[5] == 1
                             and terminal_output(step, i, command.arguments[2])
                             and graph20.use_m1(pd, constant.n, constant.k, output_head=True))
                panels = ((constant, 0),) if full_head else tuple(bounded_parts(constant))
                if exact_prefill and step_index == 0:
                    for part, column in panels:
                        constants[pd][part] = None
                    chosen[i] = tuple((part, None, column, 0, command.arguments[5], None, False) for part, column in panels)
                    continue
                for part, column, row, tile_rows in row_partitions(command, panels, row_tile, multi_variant, graph20):
                    source = projection_rows(command, row, tile_rows).arguments[1]
                    constants[pd][part] = None
                    compact = graph21 and tile_rows == 28 and graph20.use_compact(pd, part.n, part.k, command.arguments[6])
                    if scratch[pd].setdefault((part.k, part.n, tile_rows), compact) != compact:
                        raise ValueError("inconsistent dense scratch representation across shared projection calls")
                    ordinal = None
                    key = source, part.k, tile_rows
                    if not stream16_reuse or tile_rows == 28 or inputs.get(pd) != key:
                        ordinal = ordinals[pd]
                        ordinals[pd] += 1
                        statuses[pd].setdefault((ordinal, part.k, part.n, tile_rows), []).append(step_index)
                        inputs[pd] = key
                    m1_route = None
                    if full_head:
                        m1_route = "head"
                    elif graph20 is not None and tile_rows == 1 and graph20.use_m1(pd, part.n, part.k):
                        m1_route = "matrix"
                    split = (graph21 and tile_rows == 1 and ordinal is not None
                             and graph20.use_split(pd, part.n, part.k, output_head=full_head))
                    if split:
                        from .encode21 import scratch_bytes

                        split_bytes[pd] = max(split_bytes[pd], scratch_bytes(part.k // 32))
                    parts.append((part, ordinal, column, row, tile_rows, m1_route, split))
                chosen[i] = tuple(parts)
        selections.append(chosen)

    layouts = {}
    for pd in sorted(constants):
        used = [slot for owner, slot in capacities if owner == pd]
        if len(used) >= SLOT_LIMIT:
            raise ValueError("paired graph exceeds provider data allocation limit")
        slot = max(used) + 1
        if graph20 is not None:
            keys = sorted(statuses[pd], key=lambda key: (statuses[pd][key][0], statuses[pd][key][-1], key))
        else:
            keys = sorted(statuses[pd]) if shared_weights else statuses[pd]
        layout = build_arena(pd, slot, constants[pd], keys, stream16, scratch[pd], multi_variant, split_bytes[pd])
        capacities[pd, slot] = layout[0].cursor
        layouts[pd] = layout

    outputs, state, inventory, identity = [], [], [], []
    for step_index, (step, selected) in enumerate(zip(steps, selections, strict=True)):
        commands, check, replaced = [], [], Counter()
        step_identity = []
        paired, tiles, reused, rows, row_tiles = Counter(), Counter(), Counter(), Counter(), Counter()
        encoders, routes = {}, Counter()
        for i, command in enumerate(step.commands):
            if i not in selected:
                commands.append(command)
                encoders.clear()
                continue
            replaced[command.owner] += 1
            rows[command.owner] += command.arguments[5]
            for constant, ordinal, column, row, tile_rows, m1_route, split in selected[i]:
                pd = constant.owner
                if exact_prefill and step_index == 0:
                    from .shared17_exact import bind

                    shape = template(constant.k, constant.n, True)
                    commands.append(bind(command, constant, column, shape, layouts[pd], capacities))
                    tiles[pd] += 1
                    step_identity.append((i, pd, constant.k, constant.n, constant.fragments, column, tile_rows))
                    continue
                encoder = encoders[pd] if ordinal is None else None
                compact = scratch[pd][constant.k, constant.n, tile_rows]
                launches, states = bind_pair(projection_rows(command, row, tile_rows), constant, ordinal, layouts[pd], capacities, column,
                                             stream16, encoder, multi_variant, compact)
                if stream16_reuse:
                    if encoder is None:
                        encoders[pd] = launches[0]
                    else:
                        reused[pd] += 1
                if split:
                    from . import encode21

                    peak = replace(layouts[pd][1]["split"], size=encode21.scratch_bytes(constant.k // 32))
                    launches = (*encode21.replace_pack(launches[0], peak, capacities), *launches[1:])
                    routes[pd, "split"] += 1
                elif graph20 is not None and graph20.fast_pack and tile_rows == 1 and encoder is None:
                    from . import encode20

                    if encode20.supports(constant.k // 32):
                        launches = (encode20.replace_pack(launches[0], capacities), *launches[1:])
                        routes[pd, "encode"] += 1
                if m1_route is not None:
                    from .group20 import product_launches

                    launches = (*launches[:-1], *product_launches(launches[-1], capacities,
                                                                  output_head=m1_route == "head"))
                    routes[pd, m1_route] += 1
                if tile_rows == 28:
                    routes[pd, "m28"] += 1
                if compact:
                    routes[pd, "compact"] += 1
                commands.extend(launches)
                check.extend(states)
                paired[command.owner] += len(launches)
                tiles[command.owner] += 1
                row_tiles[pd, tile_rows] += 1
                entry = (i, ordinal, constant.owner, constant.k, constant.n, constant.fragments)
                if all_panels:
                    entry += (column,)
                if shared_weights:
                    entry += (row,)
                if row_tile is not None:
                    entry += (tile_rows,)
                if graph20 is not None:
                    entry += (m1_route,)
                if graph21:
                    entry += (compact, split)
                step_identity.append(entry)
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
        if shared_weights:
            inventory[-1]["projected_rows"] = [rows[pd] for pd in (0, 1)]
        if row_tile is not None:
            widths = (1, 2, 4, 28) if graph20 is not None else (1, 2, 4)
            inventory[-1]["row_tiles_by_pd"] = [{str(t): row_tiles[pd, t] for t in widths} for pd in (0, 1)]
        if graph20 is not None:
            inventory[-1]["graph20_projections_by_pd"] = [{route: routes[pd, route] for route in ("m28", "matrix", "head")}
                                                           for pd in (0, 1)]
            if graph20.fast_pack:
                inventory[-1]["graph20_fast_pack_by_pd"] = [routes[pd, "encode"] for pd in (0, 1)]
            if graph21:
                inventory[-1]["graph21_projections_by_pd"] = [dict(compact=routes[pd, "compact"], split=routes[pd, "split"])
                                                              for pd in (0, 1)]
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
    shared = None
    if shared_weights:
        from .shared17 import shared_inventory

        shared = shared_inventory(selections, transfers)
        if exact_prefill:
            shared["prefill_weight_consumer"] = "ordered-fp32-simd"
        if row_tile is not None:
            shared["prefill_weight_consumer"] = multi_variant
        identity_inputs.append(shared)
    graph20_report = None
    if graph20 is not None:
        graph20_report = graph20.report()
        routes = Counter()
        for record in inventory:
            for domain in record["graph20_projections_by_pd"]:
                routes.update(domain)
            if graph21:
                for domain in record["graph21_projections_by_pd"]:
                    routes.update(domain)
        providers = tuple(name for name, count in (("m28", routes["m28"] - routes["compact"]),
                                                   ("m1", routes["matrix"] + routes["head"]))
                          if count)
        if graph20.mode != "auto" and (graph20.m28 != ("m28" in providers) or graph20.m1 != ("m1" in providers)):
            raise ValueError("W20 requested arm did not select its reviewed projection providers")
        if graph20.fast_pack:
            if any(any(record["graph20_fast_pack_by_pd"]) for record in inventory):
                providers += ("encode",)
            elif not routes["split"]:
                raise ValueError("W20 requested fast pack found no reviewed encoding shape")
        if graph21:
            w21 = tuple(name for name in ("compact", "split") if routes[name])
            requested = {"compact": ("compact",), "split": ("split",), "both": ("compact", "split")}
            if graph20.policy21.mode != "auto" and w21 != requested[graph20.policy21.mode]:
                raise ValueError("W21 requested arm did not select its reviewed projection providers")
            graph20_report["graph21_providers"] = w21
            graph20_report["graph21_split_scratch_bytes_by_pd"] = [split_bytes[pd] for pd in (0, 1)]
            providers += w21
        graph20_report["providers"] = providers
        graph20_report["status_layout_sha256"] = sha256(json.dumps(
            [[(vars(record.view), record.error_offsets) for record in step] for step in state],
            separators=(",", ":")).encode()).hexdigest()
        graph20_report["status_records_by_step"] = [sum(len(record.error_offsets) for record in step) for step in state]
        graph20_report["scratch_bytes_by_pd"] = [layouts[pd][3].offset if pd in layouts else 0 for pd in (0, 1)]
        identity_inputs.append(graph20_report)
    seal = sha256(json.dumps(identity_inputs,
                             separators=(",", ":")).encode()).hexdigest()
    return Plan(tuple(outputs), capacities, fixed, transfers, guards, status_views, tuple(state), tuple(inventory),
                seal, stream16, shared, graph20_report)


def projection_rows(command, row, rows):
    w, source, destination, n, k, t, pitch = command.arguments
    if row == 0 and rows == t:
        return command
    source = replace(source, offset=source.offset + row*k*4, size=rows*k*4)
    destination = replace(destination, offset=destination.offset + row*pitch*4, size=((rows-1)*pitch+n)*4)
    return replace(command, arguments=(w, source, destination, n, k, rows, pitch))


def row_partitions(command, panels, choose, multi_variant, graph20=None):
    _, _, _, _, _, total, pitch = command.arguments
    if multi_variant == "three" and total > 1 and total % 2:
        raise ValueError("three-digit projection cannot lower an odd prefill tile")
    next_rows = [0] * len(panels)
    for row in range(total):
        for index, (part, column) in enumerate(panels):
            if next_rows[index] != row:
                continue
            remaining = total - row
            if graph20 is not None and graph20.use_m28(part.owner, remaining, part.n, part.k, pitch):
                yield part, column, row, 28
                next_rows[index] += 28
                continue
            tile = choose(part.owner, remaining, part.n, part.k, pitch) if choose is not None and remaining > 1 else 1
            if type(tile) is not int or tile not in (1, 2, 4) or tile > remaining:
                raise ValueError("row tiling policy returned an invalid tile")
            if multi_variant == "three" and total > 1 and tile != 2:
                raise ValueError("three-digit projection requires two tokens per prefill tile")
            if tile > 1:
                from .shared17 import row_backend

                row_backend(multi_variant).product_spans((tile, part.n, part.k//32, pitch))
            yield part, column, row, tile
            next_rows[index] += tile
