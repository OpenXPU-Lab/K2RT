# SPDX-License-Identifier: Apache-2.0
"""Physical lowering for independent projections sharing a quantized activation.

The unit of distribution is an N128 panel. A panel never aliases a peer
allocation. All concatenation is in the existing N32-major packed format.
"""
from dataclasses import dataclass, replace

from tensor.kl1_flow9.contract import MODE_BITS, N_MAX, N_ALIGN, spans
from .commands import Launch, View, Wait, lower
from .packed_math import (KERNELS_COMPACT, KERNELS_F16, KERNELS_F32, WeightShard, plan_projection,
                          projection_tiles)

GUARD = bytes((29 * i + 19) % 256 for i in range(64))


@dataclass
class Domain:
    owner: int
    commands: tuple
    regions: list
    activations: list
    outputs: list
    reductions: tuple = ()


def _groups(a, matrices, fuse):
    groups = {}
    for index, w in enumerate(matrices):
        projection_tiles(a, w)
        groups.setdefault((w.mode, None if fuse else index), []).append((index, w))
    for pairs in groups.values():
        parts, start, readers = [], 0, []
        for index, w in pairs:
            for shard in w.shards:
                readers.append((index, start, shard.column_start, shard.n))
                n = shard.kernel_n
                if len(shard.w) != n * w.k * MODE_BITS[w.mode][1] // 8 or (
                        len(shard.scales) != n * (w.k // 32) * (4 if w.scale_dtype == "f32" else 2)):
                    raise ValueError("inconsistent packed weight storage")
                parts.append(shard)
                start += n
        yield pairs[0][1], start, readers, parts


def _slice(parts, start, end):
    # Only N-aligned slices. Preserve both code and scale bytes.
    w, s, pos = [], [], 0
    for p in parts:
        lo, hi = max(start - pos, 0), min(end - pos, p.kernel_n)
        if lo < hi:
            for target, payload in ((w, p.w), (s, p.scales)):
                stride = len(payload) // p.kernel_n
                target.append(payload[lo * stride:hi * stride])
        pos += p.kernel_n
    return b"".join(w), b"".join(s)


def worth_striping(a, panels, objective):
    """Estimate saved pipeline time against extra host I/O for an independent stripe.

    Conservative KL1 planning estimates in ns, not contractual hardware rates.
    Use the smaller stripe for imbalanced requests. The scale/reduction lane
    serves one K32 block per column, even with a four-bit activation.
    """
    if objective == "resident":
        return panels >= 8
    if objective != "request":
        raise ValueError("unknown execution objective")
    saved = (panels // 2) * N_ALIGN * (a.k // 32) * len(a.tiles)
    extra = sum(len(t.x) for t in a.tiles) // 2 + 23000 * len(a.tiles)
    return panels >= 8 and saved > extra


def compile_card(a, matrices, owners, *, strategy="auto", fuse=True, panel=False, objective="resident",
                 reduction="ordered"):
    """Build owner-local streams and a routing map for logical FP32 results.

    'auto' uses column parallelism for wide work. 'single' and 'stripe'
    are diagnostics. An owner is a real grant, never synthesized here.
    """
    matrices, owners = tuple(matrices), tuple(owners)
    if (not matrices or not owners or len(set(owners)) != len(owners)
            or any(type(p) is not int or p not in (0, 1) for p in owners)
            or objective not in ("resident", "request")
            or strategy not in ("auto", "single", "stripe")
            or reduction not in ("ordered", "auto", "tree", "shared")):
        raise ValueError("physical device or planning contract")
    dtype = matrices[0].scale_dtype
    if dtype not in ("f16", "f32") or any(w.scale_dtype != dtype for w in matrices) or (panel and dtype != "f16"):
        raise ValueError("one scale ABI per graph")
    kernels = KERNELS_F16 if dtype == "f16" else KERNELS_F32
    if a.layout == "compact":
        if panel or dtype != "f16":
            raise ValueError("compact activation image mismatch")
        kernels = KERNELS_COMPACT
    if panel:
        kernels = tuple(replace(k, core_count=1) for k in kernels)
    streams = {}
    work = dict.fromkeys(owners, 0)
    for prototype, width, readers, parts in _groups(a, matrices, fuse):
        panels = width // N_ALIGN
        order = owners[:1] if strategy == "single" else sorted(owners, key=work.get)
        split = len(order) == 2 and panels >= 2 and (
            strategy == "stripe" or strategy == "auto" and worth_striping(a, panels, objective))
        cuts = (0, (panels + 1) // 2 * N_ALIGN, width) if split else (0, width)
        for pd, start, end in zip(order, cuts, cuts[1:]):
            work[pd] += end - start
            domain = streams.setdefault(pd, Domain(pd, (), [], [], []))

            def allocate(data, *, output=False, extra=0):
                slot = len(domain.regions)
                blob = GUARD + data + bytes([0x6d]) * extra + GUARD
                domain.regions.append((View(pd, slot, 0, len(blob)), blob, output))
                return View(pd, slot, len(GUARD), len(data))

            if not domain.activations:
                domain.activations.extend(allocate(t.x) for t in a.tiles)
            shards, inputs, ys = [], [], []
            for left in range(start, end, N_MAX):
                right = min(left + N_MAX, end)
                w, s = _slice(parts, left, right)
                shards.append(WeightShard(left - start, right - left, right - left, w, s))
                inputs.append((allocate(w), allocate(s)))
            local = replace(prototype, n=end - start, shards=tuple(shards))
            for tile in projection_tiles(a, local):
                m, n, *_ = tile.arguments
                size = spans(tile.arguments, scale_dtype=dtype)[-1]
                y = allocate(bytes([0xa5]) * size, output=True, extra=(32 - m) * n * 4)
                ys.append(y)
                first = start + tile.column_start
                routes = tuple((i, max(first, col) - first, dst + max(first, col) - col,
                                min(col + count, first + n) - max(first, col))
                               for i, col, dst, count in readers if col < first + n and col + count > first)
                domain.outputs.append((y, tile.row_start, m, n, routes))
            ops = plan_projection(pd, a, local, domain.activations, inputs, ys)
            sizes = {(pd, v.allocation): v.size for v, _, _ in domain.regions}
            domain.commands += lower(ops, kernels, sizes, {pd: kernels[0].capabilities})[:-1]
    for domain in streams.values():
        domain.commands += (Wait(domain.owner),)
    domains = tuple(streams.values())
    if reduction != "ordered" and (reduction != "auto" or objective == "resident"):
        if a.layout == "compact":
            _reduce_compact(domains, reduction)
        elif reduction != "auto":
            raise ValueError("explicit K32 reduction requires the compact FP16 ABI")
    return domains


def _reduce_compact(domains, policy):
    from .reduce11 import EXACT_TREE, SHARED_SCALE, bound_spans, calibrated_tree, choose

    required = {"tree": EXACT_TREE, "shared": SHARED_SCALE}.get(policy)
    for domain in domains:
        cache, commands, decisions = {}, [], []
        for command in domain.commands[:-1]:
            x, w, s, y, *shape = command.arguments
            if policy == "auto" and not calibrated_tree(shape):
                commands.append(command)
                continue
            key = (w, s, *shape[1:])
            decision = cache.get(key)
            if decision is None:
                def operand(view):
                    _, data, _ = domain.regions[view.allocation]
                    return data[view.offset:view.offset + view.size]

                decision = choose(shape, operand(w), operand(s), allow_mac_acc=policy == "shared")
                cache[key] = decision
            physical = (shape[0], *decision.shape[1:])
            if required is not None and physical[-1] != required:
                raise ValueError(f"K32 operand proof rejected explicit {policy} route for {physical[:4]}")
            if physical[-1] == SHARED_SCALE:
                region, _, output = domain.regions[s.allocation]
                payload = GUARD + decision.scales + GUARD
                domain.regions[s.allocation] = replace(region, size=len(payload)), payload, output
                s = replace(s, size=len(decision.scales))
            kernel = command.kernel
            if physical[-1] != shape[-1]:
                kernel = replace(kernel, pointer_spans=bound_spans(*physical[3:]))
            commands.append(replace(command, kernel=kernel, arguments=(x, w, s, y, *physical)))
            decisions.append(replace(decision, shape=physical))
        domain.commands = (*commands, domain.commands[-1])
        domain.reductions = tuple(decisions)


def join_streams(streams, repeats=1):
    """Interleave only independent streams, retaining one terminal fence per PD."""
    if type(repeats) is not int or not 1 <= repeats <= 64 or not streams:
        raise ValueError("graph replay count")
    groups = []
    for stream in streams:
        if len(stream) < 2 or not isinstance(stream[-1], Wait):
            raise ValueError("missing terminal fence")
        owner = stream[-1].owner
        if any(not isinstance(cmd, Launch) or cmd.owner != owner for cmd in stream[:-1]):
            raise ValueError("mixed owner or internal dependency")
        groups.append(stream[:-1])
    if len({s[-1].owner for s in streams}) != len(streams):
        raise ValueError("overlapping stream ownership")
    launches = tuple(g[i] for i in range(max(map(len, groups))) for g in groups if i < len(g))
    return launches * repeats + tuple(s[-1] for s in streams)


def prepare_card(codes, m, k, projections, *, activation_scales=1.0, available=("f16", "f32"),
                 scale_dtype="auto", layout="auto"):
    """Select an exact scale representation and the activation layout before binding.

    projections contains (GGML bytes, logical N, MAC mode) tuples. The first
    operand is signed activation codes, so no quantization policy is inferred.
    """
    from .packed_math import ScaleNeedsFP32, pack_activation_codes, prepare_weights

    projections = tuple(projections)
    if not projections or scale_dtype not in ("auto", "f16", "f32") or layout not in ("auto", "compact", "padded"):
        raise ValueError("projection contract")
    available = frozenset(available)

    def encode(dtype):
        return tuple(prepare_weights(raw, n, k, mode, activation_scales=activation_scales, scale_dtype=dtype)
                     for raw, n, mode in projections)

    if scale_dtype == "auto":
        if "f16" not in available and ("compact" not in available or layout == "padded"):
            matrices = encode("f32")
        else:
            try:
                matrices = encode("f16")
            except ScaleNeedsFP32:
                matrices = encode("f32")
    else:
        matrices = encode(scale_dtype)
    dtype = matrices[0].scale_dtype
    if layout == "auto":
        compact = dtype == "f16" and "compact" in available and (k >= 128 or "f16" not in available)
        layout = "compact" if compact else "padded"
    variant = "compact" if layout == "compact" else dtype
    if variant not in available or (layout == "compact" and dtype != "f16"):
        raise ValueError("no admitted image for the requested precision and layout")
    a = pack_activation_codes(codes, m, k, matrices[0].mode, activation_scales=activation_scales, layout=layout)
    for w in matrices:
        projection_tiles(a, w)
    return variant, a, matrices
