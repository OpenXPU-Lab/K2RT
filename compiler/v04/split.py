"""Shard heavy output projections across two KL1 address spaces."""

from collections import Counter, defaultdict
import ctypes as c
from dataclasses import dataclass, replace

from . import matrix
from .coalesce import APERTURE, ALIGNMENT, interval_views
from .commands import Copy, Launch, View, Wait, check_launch, check_view, overlaps
from .q8_panel import Packing, PanelShape


@dataclass(frozen=True)
class SplitWeight:
    file_offset: int
    view: View
    original: View
    full_shape: PanelShape
    first_output: int
    outputs: int


def aligned(size):
    return (size + ALIGNMENT - 1) & -ALIGNMENT


def select_shards(steps, capacity, weights, panels, kernels, primary, min_k, min_n,
                  min_weight_bytes, max_bridge_bytes, planes):
    occurrences = Counter()
    eligible = Counter()
    flows = defaultdict(Counter)
    for step_index, step in enumerate(steps):
        for command in step.commands:
            occurrences.update(v for v in interval_views(command) if v in weights)
            if not isinstance(command, Launch) or command.owner != primary or command.kernel not in kernels:
                continue
            w, x, y, n, k, m, pitch = command.arguments
            # An existing shard already has its assigned scale domain.
            if isinstance(weights.get(w), SplitWeight):
                continue
            if (w not in panels or panels[w].shape != PanelShape(n, k) or n < min_n or k < min_k or
                    w.size < min_weight_bytes or pitch != n or x.size != m * k * 4 or y.size != m * n * 4 or
                    overlaps(x, y) or (n * k + ALIGNMENT) * planes > APERTURE):
                continue
            check_launch(command, command.kernel, capacity)
            split_point = n // 64 * 32
            if 0 < split_point < n:
                eligible[w] += 1
                flows[w][step_index] += x.size + m * (n - split_point) * 4

    selected = {}
    used = [0] * len(steps)
    for weight, costs in flows.items():
        shape = panels[weight].shape
        cut = shape.outputs // 64 * 32
        # Only the selected typed launches count. Any other reference keeps
        # this constant in its original layout for every execution phase.
        if eligible[weight] != occurrences[weight]:
            continue
        if max_bridge_bytes is not None and any(used[step] + cost > max_bridge_bytes for step, cost in costs.items()):
            continue
        for step, cost in costs.items():
            used[step] += cost
        selected[weight] = cut
    return selected


def place_weights(capacity, weights, packing, selected, primary, peer):
    caps = dict(capacity)
    sources = {w.view: w for w in weights}
    panels = {p.source: p for p in packing}
    placements, pieces, layouts = {}, [], []
    next_slot = max(allocation for _, allocation in caps) + 1
    current = {primary: (next_slot, 0), peer: (next_slot + 1, 0)}
    next_slot += 2
    for original, left in selected.items():
        shape = panels[original].shape
        sliced = []
        for pd, begin, n in ((primary, 0, left), (peer, left, shape.outputs - left)):
            target_shape = PanelShape(n, shape.inputs)
            slot, offset = current[pd]
            if offset + target_shape.bytes > APERTURE:
                slot, offset = next_slot, 0
                next_slot += 1
            view = View(pd, slot, offset, target_shape.bytes)
            size = aligned(offset + view.size)
            current[pd] = slot, size
            caps[pd, slot] = size
            part = SplitWeight(sources[original].file_offset, view, original, shape, begin, n)
            pieces.append(part)
            layouts.append(Packing(view, view, target_shape))
            sliced.append(part)
        placements[original] = tuple(sliced)
    retained = [w for w in weights if w.view not in selected]
    retained_arenas = {(w.view.owner, w.view.allocation) for w in retained}
    for key in {(w.owner, w.allocation) for w in selected} - retained_arenas:
        del caps[key]
    out_weights = tuple(retained + pieces)
    out_packing = tuple(p for p in packing if p.source not in selected) + tuple(layouts)
    matrix.require(sum(w.view.size for w in weights) == sum(w.view.size for w in out_weights), "weight source bytes changed")
    return caps, out_weights, out_packing, placements, next_slot


def scatter(source, destination, rows, width, pitch):
    # The admitted one-term path copies directly from the compact source into
    # the destination's original row pitch. The four pointers are typed slots.
    return Launch(destination.owner, matrix.SUM, (source, source, source, source, destination, rows, width, width, pitch, 1))


def split_commands(step, placements, caps, scratch, primary, peer):
    result = []
    pending = set()

    def drain():
        result.extend(Wait(pd) for pd in sorted(pending))
        pending.clear()

    for command in step.commands:
        sliced = placements.get(command.arguments[0]) if isinstance(command, Launch) and command.arguments else None
        if sliced is None:
            if isinstance(command, Wait):
                if command.owner not in pending:
                    continue
                pending.remove(command.owner)
            elif isinstance(command, Launch):
                pending.add(command.owner)
            elif isinstance(command, Copy):
                matrix.require(not pending, "pre-existing transfer precedes a stream join")
            else:
                raise ValueError("unknown command in split schedule")
            result.append(command)
            continue

        _, x, y, n, k, rows, pitch = command.arguments
        home, remote = sliced
        left, right = home.outputs, remote.outputs
        matrix.require(command.owner == primary and left + right == n == pitch, "inconsistent split projection")
        drain()
        remote_x = View(peer, scratch, 0, x.size)
        remote_y = View(peer, scratch, aligned(x.size), rows * right * 4)
        caps[peer, scratch] = max(caps.get((peer, scratch), 0), aligned(remote_y.offset + remote_y.size))
        left_y = replace(y, size=((rows - 1) * pitch + left) * 4)
        right_y = replace(y, offset=y.offset + left * 4, size=((rows - 1) * pitch + right) * 4)
        if rows == 1:
            local_output, receive = left_y, right_y
        else:
            local_output = View(primary, scratch, 0, rows * left * 4)
            receive = View(primary, scratch, aligned(local_output.size), remote_y.size)
            caps[primary, scratch] = max(caps.get((primary, scratch), 0), aligned(receive.offset + receive.size))

        result.extend((Copy(x, remote_x), replace(command, arguments=(home.view, x, local_output, left, k, rows, left)),
                       replace(command, owner=peer, arguments=(remote.view, remote_x, remote_y, right, k, rows, right)),
                       Wait(primary), Wait(peer), Copy(remote_y, receive)))
        if rows != 1:
            result.extend((scatter(local_output, left_y, rows, left, pitch), scatter(receive, right_y, rows, right, pitch)))
            pending.add(primary)
    matrix.require(not pending, "split output is missing a terminal stream join")
    return replace(step, commands=tuple(result))


def validate_program(steps, capacities):
    for step in steps:
        active = set()
        for cmd in step.commands:
            if isinstance(cmd, Launch):
                check_launch(cmd, cmd.kernel, capacities)
                active.add(cmd.owner)
            elif isinstance(cmd, Wait):
                matrix.require(cmd.owner in active, "split graph has a spurious wait")
                active.remove(cmd.owner)
            elif isinstance(cmd, Copy):
                matrix.require(not active and cmd.source.owner != cmd.destination.owner and
                               cmd.destination.size == cmd.source.size, "split graph has an unsafe cross-domain transfer")
                check_view(cmd.source, capacities, alignment=ALIGNMENT)
                check_view(cmd.destination, capacities, alignment=ALIGNMENT)
            else:
                raise ValueError("invalid split command")
        matrix.require(not active, "split graph has unjoined streams")


def compile(steps, caps, weights, packing, kernels, terms, *, short=True, reuse=True, min_k=4096, min_n=2048,
            min_weight_bytes=8 << 20, max_bridge_bytes=None, primary=0):
    """Lower selected primary-owner projections, optionally after existing fanout.

    Weight thresholds use raw Q8_0 bytes. The optional bridge budget is a
    per-step logical byte limit for the added activation and output transfers.
    A matrix selected for splitting always uses that split in every call.
    """
    planes = {1: 1, 3: 2, 4: 2, 6: 3}.get(terms)
    matrix.require(planes is not None and primary in (0, 1) and steps and primary in {pd for pd, _ in caps} and
                   all(pd in (0, 1) for pd, _ in caps), "unsupported split domain or matrix route")
    matrix.require(all(type(n) is int and n > 0 for n in (min_k, min_n, min_weight_bytes)) and min_n >= 64 and
                   (max_bridge_bytes is None or (type(max_bridge_bytes) is int and max_bridge_bytes >= 0)),
                   "invalid matrix split thresholds")
    sources = {w.view: w for w in weights}
    panels = {p.source: p for p in packing}
    matrix.require(len(sources) == len(weights) and len(panels) == len(packing) and
                   all(p.source == p.destination and p.source in sources and p.source.size == p.shape.bytes for p in packing),
                   "split expects original Q8_0 panel identity")
    constants = {(view.owner, view.allocation) for view in sources}
    matrix.require(not any((v.owner, v.allocation) in constants for step in steps for v in step.io.values()),
                   "immutable split arena contains graph IO")
    for step in steps:
        for command in step.commands:
            for v in interval_views(command):
                if (v.owner, v.allocation) in constants:
                    matrix.require(v in sources, "split graph contains a partial or unknown constant alias")
    validate_program(steps, caps)
    selected = select_shards(steps, caps, sources, panels, kernels, primary, min_k, min_n, min_weight_bytes,
                             max_bridge_bytes, planes)
    if not selected:
        return matrix.compile_matrix(steps, caps, weights, packing, kernels, terms, short=short, reuse=reuse)

    peer = 1 - primary
    caps, weights, packing, placements, scratch = place_weights(caps, weights, packing, selected, primary, peer)
    sharded = tuple(split_commands(step, placements, caps, scratch, primary, peer) for step in steps)
    validate_program(sharded, caps)
    lowered, capacity, physical_weights, packing = matrix.compile_matrix(
        sharded, caps, weights, packing, kernels, terms, short=short, reuse=reuse)
    validate_program(lowered, capacity)
    return lowered, capacity, physical_weights, packing


def upload_weights(native, source, weights, packing, codec, limit):
    """Upload split matrices by slicing fully encoded planes and copying their maxima.

    Invoke alongside the ordinary matrix codec. Skip the returned packing
    sources in the ordinary upload loop. The raw Q8_0 matrix is read and packed
    once, so the shards use exactly the original matrix's numeric encoding.
    """
    groups = defaultdict(list)
    panel_by_view = {p.source: p for p in packing}
    for weight in weights:
        if isinstance(weight, SplitWeight):
            groups[weight.original, weight.file_offset].append(weight)
    if not groups:
        return frozenset()
    matrix.require(codec is not None and codec.planes in (1, 2, 3) and type(limit) is int and limit > 0,
                   "invalid codec or upload chunk for split weights")
    uploaded = set()
    planes = codec.planes
    for shards in groups.values():
        matrix.require(len(shards) == 2, "split matrix requires exactly two weight shards")
        home, peer = sorted(shards, key=lambda w: w.first_output)
        active = codec.for_view(home.view) if hasattr(codec, "for_view") else codec
        planes = active.planes
        shape = home.full_shape
        full_elements = shape.outputs * shape.inputs
        matrix.require(home.first_output == 0 and home.outputs == peer.first_output and
                       home.outputs + peer.outputs == shape.outputs and home.full_shape == peer.full_shape and
                       home.file_offset == peer.file_offset and home.view.owner != peer.view.owner,
                       "inconsistent split weight source or coverage")
        for block in (home, peer):
            p = panel_by_view.get(block.view)
            matrix.require(p is not None and p.destination == block.view and p.shape == PanelShape(block.outputs, shape.inputs) and
                           block.view.size == (block.outputs * shape.inputs + ALIGNMENT) * planes,
                           "incorrect split device weight layout")
        source.seek(home.file_offset)
        raw = source.read(shape.bytes)
        matrix.require(len(raw) == shape.bytes, "truncated split source weight")
        packed = c.create_string_buffer((full_elements + ALIGNMENT) * planes)
        rc = active.pack(raw, len(raw), shape.outputs, shape.inputs, planes, packed, len(packed))
        if rc:
            raise ValueError(f"full matrix encoding for split weights returned {rc}")

        for block in (home, peer):
            local = block.outputs * shape.inputs
            start = block.first_output * shape.inputs
            layout=getattr(active,"layouts",{}).get(block.view)
            if layout is None:
                segments = [(plane * full_elements + start, plane * local, local) for plane in range(planes)]
            else:
                # Partition the encoded weight, never its quantization domain.
                chunk=layout.channels_per_chunk
                matrix.require(planes in (2,3) and layout.data==replace(block.view,size=local*planes) and
                               layout.outputs==block.outputs and type(chunk) is int and 0<chunk<=block.outputs and
                               chunk%32==0 and block.outputs%chunk==0, "invalid stacked shard layout")
                width=chunk*shape.inputs
                segments=[(p*full_elements+start+i,planes*i+p*width,width)
                          for i in range(0,local,width) for p in range(planes)]
            segments.append((planes * full_elements, planes * local, planes * ALIGNMENT))
            for packed_start, device_start, length in segments:
                for delta in range(0, length, limit):
                    count = min(limit, length - delta)
                    target = replace(block.view, offset=block.view.offset + device_start + delta, size=count)
                    native.call("upload", native.session, *native.location(target), c.byref(packed, packed_start + delta), count)
            uploaded.add(block.view)
    return frozenset(uploaded)
