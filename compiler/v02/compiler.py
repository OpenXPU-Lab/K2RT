"""Legalize and lower Tensor SSA to typed commands and reusable buffer slots."""
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass
from threading import RLock
from types import MappingProxyType

import numpy as np

from compiler.v01.graph import require
from runtime.scheduler.chain import ALIGNMENT

from .ir import Graph, Node, Tensor, digest_json, specialize
from .kernels import default_registry


@dataclass(frozen=True)
class Command:
    kernel: str
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    nodes: tuple
    routes: tuple[str, ...]
    tile_rows: int | None = None
    tile_count: int | None = None
    tail_rows: int | None = None

    def report(self):
        return {"kernel": self.kernel, "inputs": self.inputs, "outputs": self.outputs, "routes": self.routes,
                "tile_rows": self.tile_rows, "tile_count": self.tile_count, "tail_rows": self.tail_rows,
                "source_nodes": [(n.name, n.op, n.inputs, dict(n.attrs)) for n in self.nodes]}


def extent(size):
    return -(-size // ALIGNMENT) * ALIGNMENT


def assign_slots(intervals, size):
    """Use closed lifetimes. Equal-phase live inputs and outputs cannot overlap."""
    slots, widths, until = {}, [], []
    for key, (first, last) in sorted(intervals.items(), key=lambda item: item[1][0]):
        width = extent(size(key))
        if width == 0:
            continue
        available = ((n, i) for i, n in enumerate(widths) if n >= width and until[i] < first)
        _, index = min(available, default=(None, len(widths)))
        if index == len(widths):
            widths.append(width)
            until.append(last)
        else:
            until[index] = last
        slots[key] = index
    return MappingProxyType(slots), tuple(widths)


@dataclass(frozen=True)
class Plan:
    graph: Graph
    tensors: MappingProxyType
    aliases: MappingProxyType
    outputs: tuple[str, ...]
    commands: tuple[Command, ...]
    lifetimes: MappingProxyType
    slots: MappingProxyType
    slot_bytes: tuple[int, ...]
    kernels: MappingProxyType
    symbols: MappingProxyType
    identity: str
    registry_identity: str

    def root(self, name):
        return self.aliases.get(name, name)

    def report(self):
        return {"schema": "k2rt.graph.plan.v02", "identity": self.identity, "graph_identity": self.graph.identity,
                "registry_identity": self.registry_identity, "symbols": dict(self.symbols), "outputs": self.outputs,
                "tensors": {name: dict(asdict(t), layout=t.layout, logical_bytes=t.bytes, span_bytes=t.span_bytes)
                            for name, t in self.tensors.items()}, "aliases": dict(self.aliases),
                "constants": {name: c.identity for name, c in self.graph.constants.items()},
                "commands": [c.report() for c in self.commands], "lifetimes": dict(self.lifetimes),
                "slots": dict(self.slots), "cpu_scratch_reserved_bytes": sum(self.slot_bytes), "slot_bytes": self.slot_bytes,
                "constant_views": [n for n, root in self.aliases.items() if root in self.graph.constants]}


def _legalize(node, symbols):
    if node.op != "reshape" or "shape" not in node.attrs:
        return node
    shape = node.attrs["shape"]
    require(isinstance(shape, tuple), "reshape requires an axis sequence")
    require(all(not isinstance(d, str) or d in symbols for d in shape), "reshape uses an unbound dimension")
    return Node(node.op, node.inputs, node.name, {**node.attrs, "shape": tuple(symbols.get(d, d) for d in shape)})


def _fusion(node, producer, tensors):
    match (producer.op, node.op):
        case ("add", "rms_norm") if node.inputs[0] == producer.name and tensors[producer.name].shape == tensors[node.name].shape:
            return "add_rms_norm", producer.inputs + node.inputs[1:]
        case ("rms_norm", "quantize_rows"):
            return "rms_quantize_rows", producer.inputs
        case ("silu", "mul"):
            other = node.inputs[1] if node.inputs[0] == producer.name else node.inputs[0]
            if tensors[producer.name].shape == tensors[node.name].shape:
                return "silu_mul", (*producer.inputs, other)
        case ("causal_mask", "softmax"):
            return "causal_softmax", producer.inputs
        case ("dequant_q8", "linear") if node.inputs[1] == producer.name:
            return "dequant_linear", (node.inputs[0], *producer.inputs, *node.inputs[2:])
        case ("rope", "cache_append") if node.inputs[1] == producer.name and node.attrs.get("axis", 0) == 0:
            return "rope_cache_append", (node.inputs[0], *producer.inputs)
    return None


def _tile_metadata(node, tensor, kernel):
    if kernel not in ("linear_q8", "dequant_linear"):
        return ()
    tile = node.attrs.get("tile_rows", 256)
    count, tail = divmod(tensor.shape[-1], tile)
    return tile, count + bool(tail), tail


def _qkv(commands):
    lowered = []
    i = 0
    while i < len(commands):
        current = commands[i]
        candidates = commands[i:i + 3]
        projection = current.nodes[0].attrs.get("group")
        if (current.kernel in ("linear", "linear_q8") and projection and len(candidates) == 3 and
            all(c.kernel == current.kernel and c.routes == current.routes and c.inputs[0] == current.inputs[0] and
                c.nodes[0].attrs.get("group") == projection for c in candidates)):
            results = tuple(c.outputs[0] for c in candidates)
            if not set(results).intersection(v for c in candidates for v in c.inputs):
                lowered.append(Command("qkv_group", tuple(v for c in candidates for v in c.inputs), results,
                                       tuple(c.nodes[0] for c in candidates), current.routes))
                i += 3
                continue
        lowered.append(current)
        i += 1
    return lowered


def _lower(nodes, uses, outputs, aliases, tensors, kernels, fuse):
    by_name = {n.name: n for n in nodes}
    merged, removed = {}, set()
    if fuse:
        for n in reversed(nodes):
            if n.name in removed or n.name in aliases or kernels[n.op].revision != "numpy/v02.1":
                continue
            for name in n.inputs:
                p = by_name.get(name)
                if (p is None or name in removed or name in aliases or uses[name] != 1 or name in outputs or
                    kernels[p.op].revision != "numpy/v02.1" or not set(kernels[p.op].routes) & set(kernels[n.op].routes)):
                    continue
                if pair := _fusion(n, p, tensors):
                    merged[n.name] = (p, *pair)
                    removed.add(name)
                    break
    commands = []
    for n in nodes:
        if n.name in removed or n.name in aliases:
            continue
        if n.name in merged:
            p, op, inputs = merged[n.name]
            routes = tuple(route for route in kernels[n.op].routes if route in kernels[p.op].routes)
            sources = (p, n)
        else:
            op, inputs, routes, sources = n.op, n.inputs, kernels[n.op].routes, (n,)
        commands.append(Command(op, inputs, (n.name,), sources, routes, *_tile_metadata(n, tensors[n.name], op)))
    return tuple(_qkv(commands) if fuse else commands)


def _compile(graph, tensors, symbols, kernels, registry_id, identity, outputs, fuse):
    tensors.update((name, c.tensor) for name, c in graph.constants.items())
    needed = set(outputs)
    live_nodes = []
    for node in reversed(graph.nodes):
        if node.name in needed:
            live_nodes.append(node)
            needed.update(node.inputs)
    nodes = tuple(_legalize(n, symbols) for n in reversed(live_nodes))
    aliases = {}
    uses = Counter(v for n in nodes for v in n.inputs)
    for n in nodes:
        require(n.op in kernels, f"unregistered operation {n.op!r}")
        try:
            args = tuple(tensors[v] for v in n.inputs)
            k = kernels[n.op]
            out = k.infer(args, n.attrs)
            require(isinstance(out, Tensor), "kernel inference must return a concrete Tensor")
            if k.revision == "numpy/v02.1" and (n.op == "transpose" or (n.op == "reshape" and args[0].layout == "dense")):
                aliases[n.name] = aliases.get(n.inputs[0], n.inputs[0])
                require(out.span_bytes <= tensors[aliases[n.name]].span_bytes, "alias exceeds root span")
            else:
                require(out.layout == "dense" and out.offset == 0, "kernel outputs must be dense with zero offset")
            tensors[n.name] = out
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"{n.name} ({n.op}): {exc}") from exc
    commands = _lower(nodes, uses, set(outputs), aliases, tensors, kernels, fuse)
    produced = {name: i for i, command in enumerate(commands) for name in command.outputs}
    first = {v: -1 for v in tensors if v in needed and (v in graph.inputs or v in graph.constants)}
    first.update(produced)
    last = dict(first)
    for i, c in enumerate(commands):
        for v in c.inputs:
            root = aliases.get(v, v)
            require(root in first and first[root] < i, f"lowering lost operand {v!r}")
            last[root] = i
    for v in outputs:
        last[aliases.get(v, v)] = len(commands)
    intervals = {v: (first[v], last[v]) for v in first}
    slots, sizes = assign_slots({v: intervals[v] for v in produced}, lambda v: tensors[v].span_bytes)
    return Plan(graph, MappingProxyType(tensors), MappingProxyType(aliases), outputs, commands,
                MappingProxyType(intervals), slots, sizes, kernels, MappingProxyType(symbols), identity, registry_id)


class Compiler:
    def __init__(self, registry=None, *, cache_size=32):
        require(type(cache_size) is int and cache_size >= 0, "invalid specialization cache bound")
        self._registry = default_registry() if registry is None else registry
        self.cache_size = cache_size
        self._cache = OrderedDict()
        self._lock = RLock()

    def compile(self, graph, bindings, *, fuse=True, expose=(), target="offline"):
        require(type(graph) is Graph and type(fuse) is bool, "graph and Boolean fusion switch required")
        require(target == "offline", "no admitted physical graph lowering for this target")
        tensors, symbols = specialize(graph, bindings)
        outputs = tuple(dict.fromkeys((*graph.outputs, *expose)))
        require(set(outputs) <= tensors.keys() | graph.constants.keys() | {n.name for n in graph.nodes}, "unknown exposed value")
        kernels, registry_id = self._registry.snapshot()
        cache_key = digest_json({"graph": graph.identity, "registry": registry_id, "fuse": fuse, "outputs": outputs,
                                 "inputs": {name: asdict(t) for name, t in tensors.items()}})
        with self._lock:
            if cache_key in self._cache:
                self._cache.move_to_end(cache_key)
                return self._cache[cache_key]
            plan = _compile(graph, tensors, symbols, kernels, registry_id, cache_key, outputs, fuse)
            if self.cache_size:
                self._cache[cache_key] = plan
                if len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
            return plan


def run_command(plan, command, args, results):
    kernel = command.kernel
    if kernel == "qkv_group":
        offset = 0
        for node, out in zip(command.nodes, results, strict=True):
            end = offset + len(node.inputs)
            plan.kernels[node.op].run(args[offset:end], out, node.attrs)
            offset = end
        return
    out, = results
    node = command.nodes[-1]
    if len(command.nodes) == 1:
        plan.kernels[kernel].run(args, out, node.attrs)
        return
    parent = command.nodes[0]
    call = lambda name, operands, target, attrs: plan.kernels[name].run(operands, target, attrs)
    if kernel == "add_rms_norm":
        call("add", args[:2], out, parent.attrs)
        call("rms_norm", (out, *args[2:]), out, node.attrs)
    elif kernel == "rms_quantize_rows":
        temporary = np.empty(out.shape, dtype=np.float32)
        call("rms_norm", args, temporary, parent.attrs)
        call("quantize_rows", (temporary,), out, node.attrs)
    elif kernel == "silu_mul":
        call("silu", args[:1], out, parent.attrs)
        call("mul", (out, args[1]), out, node.attrs)
    elif kernel == "causal_softmax":
        call("causal_mask", args, out, parent.attrs)
        call("softmax", (out,), out, node.attrs)
    elif kernel == "dequant_linear":
        call("linear_q8", args, out, node.attrs)
    elif kernel == "rope_cache_append":
        previous, x, positions = args
        np.copyto(out[:len(previous)], previous)
        call("rope", (x, positions), out[len(previous):], parent.attrs)
    else:
        raise RuntimeError(f"unknown fused command {kernel!r}")
