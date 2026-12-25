# SPDX-License-Identifier: Apache-2.0
"""Physical lowering for independent projections sharing a quantized activation.

The unit of distribution is an N128 panel. A panel never aliases a peer
allocation. All concatenation is in the existing N32-major packed format.
"""
from dataclasses import dataclass, replace

from tensor.kl1_flow9.contract import MODE_BITS, N_MAX, N_ALIGN, spans
from .commands import Launch, View, Wait, lower, compile_commands, select_image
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
    decisions: tuple = ()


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
                 reduction="ordered", catalog=None):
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
    streams, pending = {}, {}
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
            pending.setdefault(pd, []).extend(ops)

    # Freeze the actual reduction order and scale views before registry lookup.
    # There is no subsequent rewrite of the selected command or its payload.
    specialize = reduction != "ordered" and (reduction != "auto" or objective == "resident")
    if specialize and a.layout != "compact" and reduction != "auto":
        raise ValueError("explicit K32 reduction requires the compact FP16 ABI")
    for pd, domain in streams.items():
        ops, variants = pending[pd], kernels
        if specialize and a.layout == "compact":
            ops, variants = _reduce_compact(domain, ops, kernels, reduction)
        sizes = {(pd, v.allocation): v.size for v, _, _ in domain.regions}
        domain.commands, domain.decisions = compile_commands(
            ops, variants, sizes, {pd: kernels[0].capabilities}, catalog=catalog)
    return tuple(streams.values())


def _reduce_compact(domain, operations, kernels, policy):
    from .reduce11 import EXACT_TREE, SHARED_SCALE, bound_spans, calibrated_tree, choose

    required = {"tree": EXACT_TREE, "shared": SHARED_SCALE}.get(policy)
    variants = {k.signature: k for k in kernels}
    specialized = {}
    cache, commands, decisions = {}, [], []
    for command in operations:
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
        if physical[-1] != shape[-1]:
            key = physical[3:]
            if key not in specialized:
                specialized[key] = replace(variants[command.signature], pointer_spans=bound_spans(*key))
        commands.append(replace(command, arguments=(x, w, s, y, *physical)))
        decisions.append(replace(decision, shape=physical))
    domain.reductions = tuple(decisions)
    return commands, kernels + tuple(specialized.values())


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

    if type(k) is not int or k <= 0:
        raise ValueError("invalid packed width")
    formats = {"compact":("f16","compact"), "f16":("f16","padded"), "f32":("f32","padded")}
    preferred = ("compact","f16","f32") if k >= 128 else ("f16","compact","f32")
    legal = {name for name,(dtype,storage) in formats.items()
             if scale_dtype in ("auto",dtype) and layout in ("auto",storage)}
    variant = select_image(preferred, available & legal)
    try:
        matrices = encode(formats[variant][0])
    except ScaleNeedsFP32:
        # Only this exact-representation proof permits a wider scale plane.
        # Malformed weights and failed lowering never enter a second route.
        if scale_dtype != "auto" or variant == "f32":
            raise
        variant = select_image(("f32",), available & legal)
        matrices = encode("f32")
    layout = formats[variant][1]
    a = pack_activation_codes(codes, m, k, matrices[0].mode, activation_scales=activation_scales, layout=layout)
    for w in matrices:
        projection_tiles(a, w)
    return variant, a, matrices
