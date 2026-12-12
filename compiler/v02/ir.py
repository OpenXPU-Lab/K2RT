"""Tensor SSA with explicit byte spans and concrete shape specializations."""
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from json import dumps
from math import prod
from mmap import mmap
from types import MappingProxyType
from collections.abc import Mapping

import numpy as np

from compiler.v01.graph import dense_strides, require


DTYPES = {"u8": np.dtype("u1"), "i8": np.dtype("i1"), "i32": np.dtype("<i4"),
          "i64": np.dtype("<i8"), "f16": np.dtype("<f2"), "f32": np.dtype("<f4")}


def digest_json(value):
    return sha256(dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def frozen_attrs(attrs):
    def item(value):
        if type(value) in (int, float, str, bool, type(None)):
            return value
        if isinstance(value, (tuple, list)):
            return tuple(map(item, value))
        raise ValueError("operation attributes must be scalar values or sequences")

    require(isinstance(attrs, Mapping) and all(type(name) is str for name in attrs), "attributes must use string keys")
    result = {name: item(value) for name, value in attrs.items()}
    digest_json(result)
    return MappingProxyType(result)


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple
    dtype: str = "f32"
    strides: tuple | None = None
    offset: int = 0

    def __post_init__(self):
        shape = tuple(self.shape)
        require(0 < len(shape) <= 8 and all((type(d) is int and d >= 0) or
                                              (type(d) is str and bool(d)) for d in shape), "invalid tensor shape")
        require(self.dtype in DTYPES, f"unsupported tensor dtype {self.dtype!r}")
        require(type(self.offset) is int and self.offset >= 0, "invalid tensor offset")
        object.__setattr__(self, "shape", shape)
        if self.strides is not None:
            strides = tuple(self.strides)
            require(len(strides) == len(shape) and all(type(s) is int and s >= 0 for s in strides),
                    "invalid element strides")
            object.__setattr__(self, "strides", strides)

    def concrete(self, shape):
        return Tensor(shape, self.dtype, self.strides, self.offset)


@dataclass(frozen=True)
class Tensor:
    shape: tuple[int, ...]
    dtype: str = "f32"
    strides: tuple[int, ...] | None = None
    offset: int = 0

    def __post_init__(self):
        spec = TensorSpec(self.shape, self.dtype, self.strides, self.offset)
        require(all(type(d) is int for d in spec.shape), "concrete shape required")
        object.__setattr__(self, "shape", spec.shape)
        object.__setattr__(self, "strides", dense_strides(spec.shape) if spec.strides is None else spec.strides)
        require(self.span_bytes <= 2**63 - 1 and self.bytes <= 2**63 - 1, "tensor byte extent exceeds limit")

    @property
    def bytes(self):
        return prod(self.shape) * DTYPES[self.dtype].itemsize

    @property
    def span_bytes(self):
        if not self.bytes:
            return 0
        return (self.offset + 1 + sum((d - 1) * s for d, s in zip(self.shape, self.strides))) * DTYPES[self.dtype].itemsize

    @property
    def layout(self):
        if self.bytes and any(d > 1 and s == 0 for d, s in zip(self.shape, self.strides)):
            return "broadcast-view"
        return "dense" if self.strides == dense_strides(self.shape) else "strided"

    def view(self, buffer):
        dtype = DTYPES[self.dtype]
        return np.ndarray(self.shape, dtype=dtype, buffer=buffer, offset=self.offset * dtype.itemsize if self.bytes else 0,
                          strides=tuple(s * dtype.itemsize for s in self.strides))

    def check(self, value, name):
        value = np.asarray(value)
        require(value.dtype == DTYPES[self.dtype] and value.shape == self.shape,
                f"input {name!r} does not match compiled shape and dtype")
        # NumPy's empty and unit dimensions may have arbitrary strides without changing addresses.
        require(not self.bytes or (all(dim <= 1 or have == want * value.itemsize
                                       for dim, have, want in zip(self.shape, value.strides, self.strides)) and
                                  all(s >= 0 for s in value.strides)), f"input {name!r} does not match compiled strides")
        return value


def dynamic_bytes(value, tensor):
    if tensor.layout == "dense" and tensor.offset == 0:
        return value.tobytes(order="C")
    image = bytearray(tensor.span_bytes)
    np.copyto(tensor.view(image), value)
    return image


def _readonly_backing(array):
    # A view can advertise read-only while its root buffer is mutable. Borrow
    # only known immutable bytes and explicitly read-only file mappings.
    root = array
    while isinstance(root, (np.ndarray, memoryview)):
        root = root.base if isinstance(root, np.ndarray) else root.obj
    return type(root) is bytes or (type(root) is mmap and memoryview(root).readonly)


@dataclass(frozen=True, init=False)
class Constant:
    tensor: Tensor
    identity: str
    _storage: object = field(compare=False, repr=False)

    def __init__(self, tensor, identity, buffer):
        require(type(tensor) is Tensor, "constant requires a concrete tensor descriptor")
        raw = memoryview(buffer)
        require(raw.c_contiguous and raw.nbytes == tensor.span_bytes, "constant backing span differs from tensor descriptor")
        if type(buffer) is bytes:
            stable = buffer
        elif not raw.nbytes:
            stable = b""
        elif _readonly_backing(raw):
            stable = raw.cast("B")
        else:
            stable = raw.tobytes()
        digest = digest_json({"tensor": asdict(tensor), "sha256": sha256(stable).hexdigest()})
        require(identity is None or (type(identity) is str and identity == digest), "constant content identity mismatch")
        object.__setattr__(self, "tensor", tensor)
        object.__setattr__(self, "identity", digest)
        object.__setattr__(self, "_storage", stable)

    @property
    def buffer(self):
        # Give callers an independent borrowed view they may release safely.
        return self._storage if type(self._storage) is bytes else memoryview(self._storage)

    @classmethod
    def snapshot(cls, value):
        value = np.asarray(value)
        dtype = next((kind for kind, dt in DTYPES.items() if dt == value.dtype), None)
        require(dtype is not None, f"unsupported constant NumPy dtype {value.dtype}")
        tensor = Tensor(value.shape, dtype)
        return cls(tensor, None, value if value.flags.c_contiguous else value.tobytes(order="C"))


@dataclass(frozen=True)
class Node:
    op: str
    inputs: tuple[str, ...]
    name: str
    attrs: MappingProxyType

    def __post_init__(self):
        require(type(self.op) is str and bool(self.op) and type(self.name) is str and bool(self.name),
                "operation and SSA names must be nonempty strings")
        require(isinstance(self.inputs, (list, tuple)) and all(type(v) is str and bool(v) for v in self.inputs),
                "node operands must be an SSA name sequence")
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "attrs", frozen_attrs(self.attrs))


@dataclass(frozen=True)
class Graph:
    inputs: MappingProxyType
    constants: MappingProxyType
    nodes: tuple[Node, ...]
    outputs: tuple[str, ...]
    identity: str | None = None

    def __post_init__(self):
        require(isinstance(self.inputs, Mapping) and isinstance(self.constants, Mapping) and
                isinstance(self.nodes, (tuple, list)) and isinstance(self.outputs, (tuple, list)),
                "invalid graph declarations")
        inputs, constants = dict(self.inputs), dict(self.constants)
        nodes, outputs = tuple(self.nodes), tuple(self.outputs)
        require(all(type(t) is TensorSpec for t in inputs.values()) and all(type(c) is Constant for c in constants.values()),
                "graph inputs and constants require verified descriptors")
        require(all(type(name) is str and bool(name) for name in (*inputs, *constants, *outputs)) and
                not inputs.keys() & constants.keys(), "invalid or duplicate graph input name")
        defined = set(inputs) | set(constants)
        for node in nodes:
            require(type(node) is Node and node.name not in defined and set(node.inputs) <= defined,
                    "invalid SSA definition or dependency")
            defined.add(node.name)
        require(outputs and len(set(outputs)) == len(outputs) and set(outputs) <= defined,
                "unique, defined graph outputs required")
        expected = digest_json({"inputs": {name: asdict(t) for name, t in inputs.items()},
                                "constants": {name: c.identity for name, c in constants.items()},
                                "nodes": [(n.op, n.inputs, n.name, dict(n.attrs)) for n in nodes], "outputs": outputs})
        require(self.identity is None or (type(self.identity) is str and self.identity == expected), "graph content identity mismatch")
        object.__setattr__(self, "inputs", MappingProxyType(inputs))
        object.__setattr__(self, "constants", MappingProxyType(constants))
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "outputs", outputs)
        object.__setattr__(self, "identity", expected)


class Builder:
    """Build a tensor graph without embedding a particular model's flow into execution."""

    def __init__(self):
        self._inputs = {}
        self._constants = {}
        self._nodes = []
        self._names = set()

    def _define(self, name):
        require(type(name) is str and bool(name) and name not in self._names, f"invalid or duplicate SSA name {name!r}")
        self._names.add(name)
        return name

    def input(self, name, shape, dtype="f32", strides=None, *, offset=0):
        spec = TensorSpec(shape, dtype, strides, offset)
        self._inputs[self._define(name)] = spec
        return name

    def constant(self, name, array):
        value = array if type(array) is Constant else Constant.snapshot(array)
        self._constants[self._define(name)] = value
        return name

    def emit(self, op, *inputs, name=None, **attrs):
        require(type(op) is str and bool(op), "operation name required")
        require(all(type(v) is str and v in self._names for v in inputs), f"undefined operand to {op!r}")
        node = Node(op, inputs, name if name is not None else f"{op}.{len(self._nodes)}", attrs)
        name = self._define(node.name)
        self._nodes.append(node)
        return name

    def finish(self, *outputs):
        return Graph(self._inputs, self._constants, self._nodes, outputs)


def specialize(graph, bindings):
    require(bindings.keys() == graph.inputs.keys(), "dynamic input names differ from the graph")
    symbols, tensors = {}, {}
    for name, spec in graph.inputs.items():
        value = np.asarray(bindings[name])
        require(value.ndim == len(spec.shape), f"input {name!r} has wrong rank")
        for dim, actual in zip(spec.shape, value.shape):
            expected = symbols.setdefault(dim, actual) if isinstance(dim, str) else dim
            require(actual == expected, f"input {name!r} disagrees with dimension {dim!r}")
        tensor = spec.concrete(value.shape)
        tensor.check(value, name)
        tensors[name] = tensor
    return tensors, symbols
