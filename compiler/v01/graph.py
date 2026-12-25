"""Static SSA and target-independent command planning for the offline graph entries."""
from dataclasses import asdict, dataclass
from math import prod
from types import MappingProxyType
from typing import Mapping


TYPE_BYTES = {"i8": 1, "i32": 4, "bf16": 2, "f32": 4}
DOT_TILE = 128
ACCUM_K_MAX = (2**31 - 1) // (128 * 128)


def require(ok, why):
    if not ok:
        raise ValueError(why)


def dense_strides(shape):
    return tuple(prod(shape[i + 1:]) for i in range(len(shape)))


@dataclass(frozen=True)
class Tensor:
    shape: tuple[int, ...]
    dtype: str
    strides: tuple[int, ...] | None = None
    offset: int = 0

    def __post_init__(self):
        require(isinstance(self.shape, tuple) and 0 < len(self.shape) <= 4
                and all(type(d) is int and d > 0 for d in self.shape), "positive static tensor shape required")
        require(self.dtype in TYPE_BYTES, f"unsupported dtype {self.dtype}")
        if self.strides is None:
            object.__setattr__(self, "strides", dense_strides(self.shape))
        require(isinstance(self.strides, tuple) and len(self.shape) == len(self.strides)
                and all(type(s) is int and s >= 0 for s in self.strides), "invalid element strides")
        require(type(self.offset) is int and self.offset >= 0 and
                max(self.span_bytes, self.bytes) <= 2**31 - 1, "tensor byte extent exceeds limit")

    @property
    def bytes(self):
        return prod(self.shape) * TYPE_BYTES[self.dtype]

    @property
    def span_bytes(self):
        return (self.offset + 1 + sum((n - 1) * s for n, s in zip(self.shape, self.strides))) * TYPE_BYTES[self.dtype]

    @property
    def layout(self):
        if any(n > 1 and s == 0 for n, s in zip(self.shape, self.strides)):
            return "broadcast-view"
        if self.strides == dense_strides(self.shape):
            return "dense"
        return "strided"


@dataclass(frozen=True)
class Node:
    op: str
    inputs: tuple[str, ...]
    output: str
    axes: tuple[int, ...] = ()

    def __post_init__(self):
        require(isinstance(self.inputs, (tuple, list)) and all(isinstance(v, str) and v for v in self.inputs)
                and isinstance(self.axes, (tuple, list)), "invalid node input or axes sequence")
        require(isinstance(self.op, str) and self.op and isinstance(self.output, str) and self.output,
                "invalid operation or SSA value name")
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "axes", tuple(self.axes))


@dataclass(frozen=True)
class Graph:
    inputs: Mapping[str, Tensor]
    nodes: tuple[Node, ...]
    outputs: tuple[str, ...]
    constants: tuple[str, ...] = ()

    def __post_init__(self):
        require(isinstance(self.inputs, Mapping) and all(isinstance(v, str) and v for v in self.inputs),
                "invalid graph input mapping")
        require(all(isinstance(values, (tuple, list)) for values in (self.nodes, self.outputs, self.constants)),
                "invalid graph nodes, outputs or constants sequence")
        require(all(isinstance(n, Node) for n in self.nodes) and
                all(isinstance(v, str) and v for v in (*self.outputs, *self.constants)), "invalid graph values")
        object.__setattr__(self, "inputs", MappingProxyType(dict(self.inputs)))
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "outputs", tuple(self.outputs))
        object.__setattr__(self, "constants", tuple(self.constants))


CONTRACTS = {
    "transpose": "read-only alias, permuted shape and element strides",
    "dot_i8": "[M,K] × [N,K] -> [M,N], signed I8, exact I32 accumulation",
    "requantize": "signed I32 right shift, ties away from zero, clamp [-128,127]",
    "row_absmax": "finite absolute max over final axis, BF16 expands exactly to FP32",
    "row_scale": "FP32 absmax/127, zero row scale is zero",
    "quantize": "FP32 input × (127/absmax), ties to even, clamp [-128,127]",
    "dequantize": "FP32(I32) × channel scale, then token scale, optional fused FP32 bias, BF16 RNE",
    "add": "FP32 addition with trailing NumPy-style broadcast",
    "mul": "FP32 multiplication with trailing NumPy-style broadcast",
    "relu": "finite FP32 max(x, +0)",
    "softmax": "stable FP32 final-axis softmax, optional broadcast binary I8 keep mask, all-masked rows return +0",
    "rms_norm": "FP32 final-axis RMSNorm with a channel weight vector and positive scalar epsilon",
}


def broadcast(a, b):
    a, b = (1,) * max(0, len(b) - len(a)) + a, (1,) * max(0, len(a) - len(b)) + b
    require(all(i == j or 1 in (i, j) for i, j in zip(a, b)), "incompatible broadcast")
    return tuple(max(i, j) for i, j in zip(a, b))


def infer(node, ts):
    dtype = tuple(t.dtype for t in ts)
    shapes = tuple(t.shape for t in ts)
    op = node.op
    require(op == "transpose" or not node.axes, f"unexpected axes for {op}")
    if op == "transpose":
        require(len(ts) == 1 and all(type(a) is int for a in node.axes) and
                sorted(node.axes) == list(range(len(shapes[0]))), "invalid transpose permutation")
        a, = ts
        return Tensor(tuple(a.shape[i] for i in node.axes), a.dtype,
                      tuple(a.strides[i] for i in node.axes), a.offset)
    if op == "dot_i8":
        require(dtype == ("i8", "i8") and all(len(s) == 2 for s in shapes) and
                shapes[0][1] == shapes[1][1] <= ACCUM_K_MAX, "I8 dot shape or accumulator limit")
        return Tensor((shapes[0][0], shapes[1][0]), "i32")
    if op == "requantize":
        require(dtype == ("i32", "i8") and len(shapes[0]) == 2 and shapes[1] == shapes[0][1:],
                "per-channel requantization expects [M,N] and [N]")
        return Tensor(shapes[0], "i8")
    if op == "row_absmax":
        require(dtype in (("bf16",), ("f32",)) and len(shapes[0]) == 2, "row absmax requires a float matrix")
        return Tensor(shapes[0][:1], "f32")
    if op == "row_scale":
        require(dtype == ("f32",) and len(shapes[0]) == 1, "row scale requires FP32 peaks")
        return Tensor(shapes[0], "f32")
    if op == "quantize":
        require(dtype in (("bf16", "f32"), ("f32", "f32")) and len(shapes[0]) == 2 and
                shapes[1] == shapes[0][:1], "token quantization requires matrix and row peaks")
        return Tensor(shapes[0], "i8")
    if op == "dequantize":
        require(dtype in (("i32", "f32", "bf16"), ("i32", "f32", "bf16", "bf16")) and
                len(shapes[0]) == 2 and shapes[1] == shapes[0][:1] and
                all(s == shapes[0][1:] for s in shapes[2:]), "scaled epilogue requires [M,N], [M], [N] and optional [N]")
        return Tensor(shapes[0], "bf16")
    if op in ("add", "mul"):
        require(dtype == ("f32", "f32"), f"broadcast {op} requires FP32")
        return Tensor(broadcast(*shapes), "f32")
    if op == "relu":
        require(dtype == ("f32",), "relu requires FP32")
        return Tensor(shapes[0], "f32")
    if op == "softmax":
        require(dtype in (("f32",), ("f32", "i8")) and len(shapes[0]) >= 2,
                "softmax requires rank 2–4 FP32 with optional I8 mask")
        require(len(shapes) == 1 or broadcast(*shapes) == shapes[0], "mask would expand softmax shape")
        return Tensor(shapes[0], "f32")
    if op == "rms_norm":
        require(dtype == ("f32", "f32", "f32") and len(shapes[0]) >= 2 and shapes[1] == shapes[0][-1:]
                and shapes[2] == (1,), "RMSNorm requires FP32 values, channel weights and scalar epsilon")
        return Tensor(shapes[0], "f32")
    raise ValueError(f"operation {op!r} has no offline lowering")


@dataclass(frozen=True)
class Command:
    op: str
    inputs: tuple[str, ...]
    output: str
    tile: int | None = None
    groups: int | None = None
    tail: int | None = None


@dataclass(frozen=True)
class Plan:
    graph: Graph
    tensors: Mapping[str, Tensor]
    commands: tuple[Command, ...]
    lifetimes: Mapping[str, tuple[int, int]]
    aliases: Mapping[str, str]
    slots: Mapping[str, int]
    slot_bytes: tuple[int, ...]
    folded_constant_views: tuple[str, ...]
    logical_macs: int

    def report(self):
        return {"schema": "k2rt.graph.plan.v01", "inputs": list(self.graph.inputs), "outputs": self.graph.outputs,
                "constants": self.graph.constants, "values": {
                    name: dict(asdict(t), layout=t.layout, logical_bytes=t.bytes, span_bytes=t.span_bytes)
                    for name, t in self.tensors.items()},
                "logical_nodes": [dict(asdict(n), contract=CONTRACTS[n.op]) for n in self.graph.nodes],
                "commands": [asdict(c) for c in self.commands], "aliases": dict(self.aliases), "slots": dict(self.slots),
                "slot_bytes": self.slot_bytes, "lifetimes": dict(self.lifetimes),
                "folded_constant_views": self.folded_constant_views, "logical_signed_i8_macs": self.logical_macs,
                "planned": {"placement": "host-local", "transfer_route": "host-only", "device_launches": 0,
                            "device_waits": 0, "device_bytes": 0,
                            "native_scratch_reserved_bytes": sum(self.slot_bytes),
                            "native_host_input_span_bytes": sum(t.span_bytes for t in self.graph.inputs.values()),
                            "native_output_read_bytes": sum(self.tensors[v].bytes for v in self.graph.outputs)},
                "entry_capabilities": {"native-reference": "typed byte views and planned scratch reuse",
                                       "iree-local-sync": "LLVM CPU, logical dense inputs at module boundary",
                                       "kl1-device": "generic graph binding absent; requires a target-specific admitted plan",
                                       "iree-k200": "generic graph binding absent; requires a target-specific admitted plan"}}


def compile_graph(graph, *, fuse=True, target="host"):
    require(target == "host", f"unsupported target {target}: no admitted generic device graph binding")
    require(graph.inputs and graph.nodes and graph.outputs and len(set(graph.outputs)) == len(graph.outputs),
            "inputs, nodes and unique outputs required")
    require(set(graph.constants) <= graph.inputs.keys() and len(set(graph.constants)) == len(graph.constants),
            "constants must name bound inputs")
    tensors = dict(graph.inputs)
    require(all(isinstance(v, str) and v and isinstance(t, Tensor) for v, t in tensors.items()),
            "invalid tensor input descriptor")
    uses = {v: [] for v in tensors}
    macs = 0
    for i, n in enumerate(graph.nodes):
        require(isinstance(n, Node) and isinstance(n.output, str) and n.output and isinstance(n.inputs, tuple)
                and n.output not in tensors and all(v in tensors for v in n.inputs), "invalid SSA definition or dependency")
        tensors[n.output] = infer(n, [tensors[v] for v in n.inputs])
        uses[n.output] = []
        for v in n.inputs:
            uses[v].append(i)
        if n.op == "dot_i8":
            macs += prod(tensors[n.output].shape) * tensors[n.inputs[0]].shape[-1]
    require(all(v in tensors for v in graph.outputs), "unknown graph output")
    for v in graph.outputs:
        uses[v].append(len(graph.nodes))
    require(all(uses.values()), "unused SSA value")

    # Fuse only when a dot has one consumer. The dataflow can be non-adjacent.
    folded = {}
    if fuse:
        for n in graph.nodes:
            if n.op != "dot_i8" or len(uses[n.output]) != 1 or uses[n.output][0] >= len(graph.nodes):
                continue
            consumer = graph.nodes[uses[n.output][0]]
            if consumer.op in ("requantize", "dequantize") and consumer.inputs[0] == n.output:
                folded[n.output] = n
    commands, aliases, folded_views = [], {}, []
    for n in graph.nodes:
        if n.output in folded:
            continue
        if n.op == "transpose":
            origin = aliases.get(n.inputs[0], n.inputs[0])
            aliases[n.output] = origin
            if origin in graph.constants:
                folded_views.append(n.output)
            continue
        producer = folded.get(n.inputs[0])
        op, inputs = (n.op, n.inputs) if producer is None else ("dot_" + n.op, producer.inputs + n.inputs[1:])
        if producer or n.op == "dot_i8":
            k = tensors[inputs[0]].shape[-1]
            commands.append(Command(op, inputs, n.output, DOT_TILE, (k + DOT_TILE - 1) // DOT_TILE, k % DOT_TILE))
        else:
            commands.append(Command(op, inputs, n.output))

    first = {v: -1 for v in graph.inputs}
    first.update({c.output: i for i, c in enumerate(commands)})
    last = dict(first)
    for i, c in enumerate(commands):
        for v in c.inputs:
            last[aliases.get(v, v)] = i
    for v in graph.outputs:
        last[aliases.get(v, v)] = len(commands)
    slots, widths, until = {}, [], []
    for i, c in enumerate(commands):
        v = c.output
        width = (tensors[v].bytes + 63) // 64 * 64
        candidates = [(w, s) for s, w in enumerate(widths) if w >= width and until[s] < i]
        if candidates:
            _, s = min(candidates)
            until[s] = last[v]
        else:
            s = len(widths)
            widths.append(width)
            until.append(last[v])
        slots[v] = s
    lifetimes = {v: (first[v], last[v]) for v in first}
    return Plan(graph, MappingProxyType(tensors), tuple(commands), MappingProxyType(lifetimes),
                MappingProxyType(aliases), MappingProxyType(slots), tuple(widths), tuple(folded_views), macs)
