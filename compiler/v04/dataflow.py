# SPDX-License-Identifier: Apache-2.0
"""Ordered packed projections with explicit activation contracts on their edges."""
from dataclasses import dataclass, field, replace
from functools import lru_cache
from struct import Struct

from tensor.kl1_bridge11.contract import A4, COMPACT, RELU, Shape, physical
from tensor.kl1_flow9.contract import MODE_BITS, group_count
from .commands import BUFFER, U32, Kernel, Operation, Signature, View, lower, compile_commands, select_image
from .packed_graph import GUARD
from .packed_math import KERNELS_COMPACT, Weights, pack_activation_codes


@dataclass(frozen=True)
class Layer:
    weights: Weights
    # Edge returns signed *codes*, with no implicit factor applied to the next product.
    # None selects per-row power-of-two quantization and restores the next result.
    shift: int | None = 0
    relu: bool = False


@dataclass
class Stream:
    owner: int
    regions: list = field(default_factory=list)
    inputs: list = field(default_factory=list)
    outputs: list = field(default_factory=list)
    records: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    mutable: dict = field(default_factory=dict)
    commands: tuple = ()
    decisions: tuple = ()

    def reserve(self, data, *, mutable=False, extra=0):
        slot = len(self.regions)
        blob = GUARD + data + b"\x6d" * extra + GUARD
        self.regions.append((View(self.owner, slot, 0, len(blob)), blob, mutable))
        if mutable:
            self.mutable[slot] = len(data)
        return View(self.owner, slot, len(GUARD), len(data))


FIXED = Kernel(Signature("encode_k32", ("f32", "signed", "status"), ("strided", "compact")),
               "k2rt_bridge11", (BUFFER,) * 3 + (U32,) * 5, 4, 16, frozenset({"kl1.cl"}),
               lambda args: physical(args).spans)


FAST = replace(FIXED, symbol="k2rt_bridge11_fast",
               signature=replace(FIXED.signature, operation="encode_k32_parallel"))
DYNAMIC = Kernel(Signature("normalize_k32", ("f32", "signed", "rowmeta"), ("strided", "compact")),
                 "k2rt_bridge11_dynamic", (BUFFER,) * 3 + (U32,) * 4, 4, 16, FIXED.capabilities,
                 lambda args: physical(args, "dynamic").spans)


DYNAMIC_FAST = replace(DYNAMIC, symbol="k2rt_bridge11_dynamic_fast",
                       signature=replace(DYNAMIC.signature, operation="normalize_k32_parallel"))


DYNAMIC_MAX = replace(DYNAMIC, symbol="k2rt_bridge11_dynamic_max",
                      signature=replace(DYNAMIC.signature, operation="normalize_k32_signed_max"))


def _scale_spans(args):
    m, n = args
    if not (1 <= m <= 32 and 128 <= n <= 4096 and n % 128 == 0):
        raise ValueError("row factor geometry")
    return m * n * 4, m * 64, m * n * 4


RESTORE = Kernel(Signature("restore_rows", ("f32", "rowmeta", "f32"), ("row-major",)),
                 "k2rt_rowscale11", (BUFFER,) * 3 + (U32,) * 2, 4, 16, FIXED.capabilities, _scale_spans)


@lru_cache(maxsize=128)
def _transpose_plan(m, k):
    groups = k // 32
    pitch = (m + 3) & ~3
    size = ((groups - 1) * pitch + 32) * 32
    return Struct("32s" * (m * groups)), groups, bytes((pitch - m) * 32), size


def _input_tile(raw, first, m):
    if MODE_BITS[first.mode][0] == 4:
        return pack_activation_codes(raw, m, first.k, first.mode, layout="compact").tiles[0].x
    # The same 32-byte code blocks, transposed as slices in the host ABI.
    layout, groups, pad, size = _transpose_plan(m, first.k)
    blocks = layout.unpack(raw)
    return pad.join(b"".join(blocks[i::groups]) for i in range(groups)).ljust(size, b"\0")


def encode_inputs(streams, first, codes):
    rows = sum(m for stream in streams for _, _, m in stream.inputs)
    if type(codes) is not bytes or len(codes) != rows * first.k:
        raise ValueError("one signed byte per logical input element")
    return tuple(_input_tile(codes[start * first.k:(start + m) * first.k], first, m)
                 for stream in streams for _, start, m in stream.inputs)


def compile_chain(layers, rows, owners, *, strategy="auto", host_edges=False, images=(), peers=(), reuse=True,
                  catalog=None):
    """Tile independent rows, keep their entire dependency chains on one owner.

    'host_edges' is the explicit transfer control. It emits no encoding kernel.
    """
    layers, owners = tuple(layers), tuple(owners)
    if (not layers or not owners or len(set(owners)) != len(owners)
            or any(type(p) is not int or p not in (0, 1) for p in owners)
            or strategy not in ("single", "stripe", "auto") or type(host_edges) is not bool
            or type(rows) is not int or not 1 <= rows <= 64):
        raise ValueError("invalid card plan")
    images = frozenset(images)
    peers = tuple(peers)
    terminal = len(layers) - 1
    last = layers[-1].weights
    if (type(reuse) is not bool or len(peers) > 3 or peers and (host_edges or not terminal)
            or any(w.k != last.k or MODE_BITS.get(w.mode, (None,))[0] != MODE_BITS.get(last.mode, (None,))[0]
                   for w in peers)):
        raise ValueError("terminal readers require the same encoding and K")
    layers += tuple(Layer(w) for w in peers)
    limit = 32
    for i, layer in enumerate(layers):
        w = layer.weights
        if (len(w.shards) != 1 or w.scale_dtype != "f16" or w.mode not in MODE_BITS
                or w.activation_scales != (1.,) * (w.k // 32) or w.shards[0].n != w.n
                or not 0 < w.n <= w.shards[0].kernel_n or w.shards[0].column_start
                or type(layer.relu) is not bool or (layer.shift is not None and (
                    type(layer.shift) is not int or not 0 <= layer.shift <= 30))):
            raise ValueError("expected one compact, unit-input projection")
        limit = min(limit, 64 // group_count(w.k, w.mode))
        if i >= terminal:
            if layer.shift != 0 or layer.relu:
                raise ValueError("terminal output must be FP32")
        elif host_edges and layer.shift is None:
            raise ValueError("dynamic edges require device restore")
        elif w.n != layers[i + 1].weights.k or not 32 <= w.n <= 1024 or w.n % 32:
            raise ValueError("incompatible edge")
    # Only split a small row count voluntarily for a wide dynamic edge.
    wide = rows >= 2 and any(l.shift is None and l.weights.n >= 1024 for l in layers[:terminal])
    if strategy == "single" or strategy == "auto" and rows <= limit and not wide:
        owners = owners[:1]
    count = max((rows + limit - 1) // limit, min(rows, len(owners)))
    if count > 8:
        raise ValueError("split request into smaller batches")
    registry = KERNELS_COMPACT + (FIXED, FAST, DYNAMIC, DYNAMIC_FAST, DYNAMIC_MAX, RESTORE)
    # Decide once per constant, independent of row partition and changing activations.
    variants = []
    for layer in layers:
        w = layer.weights
        shard = w.shards[0]
        order, scale_data = 1, shard.scales
        kernel = KERNELS_COMPACT[tuple(MODE_BITS).index(w.mode)]
        if not host_edges and ("shared" in images or "tree" in images and w.mode == 19):
            from .reduce11 import choose, bound_spans
            decision = choose((1, shard.kernel_n, w.k // 32, w.mode, 1), shard.w, shard.scales,
                              allow_mac_acc="shared" in images)
            if decision.shape[-1] == 3 or decision.shape[-1] == 2 and "tree" in images:
                order, scale_data = decision.shape[-1], decision.scales
                signature = replace(kernel.signature, operation="reduce_k32_" + str(order))
                kernel = replace(kernel, signature=signature, pointer_spans=bound_spans(w.mode, order),
                                 symbol="k2rt_shared11" if order == 3 else kernel.symbol)
                if kernel not in registry:
                    registry += (kernel,)
        variants.append((kernel, order, scale_data))
    streams = []
    for index, pd in enumerate(owners[:count]):
        stream, ops = Stream(pd), []
        constants = []
        for layer, (_, _, scale_data) in zip(layers, variants, strict=True):
            constants.append((stream.reserve(layer.weights.shards[0].w), stream.reserve(scale_data)))
        for tile in range(index, count, len(owners)):
            start = rows * tile // count
            m = rows * (tile + 1) // count - start
            meta = None
            for i, layer in enumerate(layers):
                if i > terminal and not reuse:
                    # Explicit duplicate-encoding control. Re-read the same producer.
                    source, _, shape = stream.edges[-1]
                    a = stream.reserve(bytes(shape.spans[1]), mutable=True)
                    record = stream.reserve(b"\xff" * shape.spans[2], mutable=True)
                    stream.records.append(record)
                    stream.edges.append((source, a, shape))
                    meta = record if shape.shift is None else None
                    ops.append(Operation(pd, bridge.signature, (source, a, record, *shape.scalars)))
                w = layer.weights
                n = w.shards[0].kernel_n
                kernel, order, _ = variants[i]
                args = (m, n, w.k // 32, w.mode, order)
                a_size, w_size, s_size, y_size = kernel.pointer_spans(args)
                weight, scales = constants[i]
                if (weight.size, scales.size) != (w_size, s_size):
                    raise ValueError("physical weight extent")
                if i == 0:
                    a = stream.reserve(bytes(a_size), mutable=True)
                    stream.inputs.append((a, start, m))
                if a.size != a_size:
                    raise ValueError("incompatible activation layout")
                y = stream.reserve(b"\xa5" * y_size, mutable=True, extra=(32 - m) * n * 4)
                ops.append(Operation(pd, kernel.signature, (a, weight, scales, y, *args)))
                if meta is not None:
                    restored = stream.reserve(b"\xa5" * y_size, mutable=True)
                    ops.append(Operation(pd, RESTORE.signature, (y, meta, restored, m, n)))
                    y = restored
                if i >= terminal:
                    stream.outputs.append((y, start, m, n, w.n))
                    continue
                meta = None
                bits = MODE_BITS[layers[i + 1].weights.mode][0]
                flags = COMPACT | (A4 if bits == 4 else 0) | (RELU if layer.relu else 0)
                shape = Shape(m, w.n, n, flags, layer.shift)
                dynamic = layer.shift is None
                _, size, status = physical(shape.scalars, "dynamic" if dynamic else "fixed").spans
                a = stream.reserve(bytes(size), mutable=True)
                stream.edges.append((y, a, shape))
                if not host_edges:
                    record = stream.reserve(b"\xff" * status, mutable=True)
                    stream.records.append(record)
                    if dynamic:
                        meta = record
                        eligible = {"dynamic_max":DYNAMIC_MAX, "dynamic_fast":DYNAMIC_FAST} if shape.groups >= 2 else {}
                        eligible["dynamic"] = DYNAMIC
                    else:
                        eligible = {"fast":FAST} if m >= 6 else {}
                        eligible["fixed"] = FIXED
                    args = (y, a, record, *shape.scalars)
                    choices = {name:Operation(pd,k.signature,args) for name,k in eligible.items()}
                    # Baseline encoders were implicit in the original compiler
                    # API. The session checks the selected image bytes on open.
                    name = select_image(choices, images | {"fixed","dynamic"},
                                        catalog=catalog, operations=choices)
                    bridge = eligible[name]
                    ops.append(choices[name])
        capacities = {(pd, v.allocation): v.size for v, _, _ in stream.regions}
        stream.commands, stream.decisions = compile_commands(
            ops, registry, capacities, {pd: FIXED.capabilities | KERNELS_COMPACT[0].capabilities},
            catalog=catalog)
        streams.append(stream)
    return tuple(streams)
