"""ctypes caller for the externally admitted native provider."""

import ctypes as c
from hashlib import sha256
from dataclasses import dataclass
import os
from typing import NamedTuple
from threading import get_ident

from compiler.v04.commands import BUFFER, Copy, Launch, Wait, check_view
from compiler.v04.graph7 import COPY_READ, COPY_WRITE, ORDINARY, overlap_schedule


U8, U32, U64, I32, Handle = c.c_uint8, c.c_uint32, c.c_uint64, c.c_int32, c.c_void_p


class Grant(c.Structure):
    _fields_ = [("pd", U32), ("ordinal", I32), ("generation", U64), ("pci", U64), ("model", U64)]


class Image(c.Structure):
    _fields_ = [("symbol", c.c_char_p), ("sha256", c.c_char_p), ("pc", U32), ("clusters", U32),
                ("cores", U32), ("arg_count", U32), ("kinds", U8 * 16)]


class Arg(c.Structure):
    _fields_ = [("value", U64), ("offset", U64), ("bytes", U64), ("kind", U32), ("reserved", U32)]


GRAPH_LAUNCH, GRAPH_MATRIX, GRAPH_COPY, GRAPH_WAIT = range(1, 5)
GRAPH_AUX = 7


@dataclass(frozen=True)
class AuxiliaryLaunch(Launch):
    """An independently placed native graph lane. No implicit dependency edges."""


GRAPH_OPERATIONS = {GRAPH_AUX: "aux_launch", GRAPH_LAUNCH: "launch", GRAPH_MATRIX: "matrix", GRAPH_COPY: "copy", GRAPH_WAIT: "wait",
                    COPY_READ: "copy", COPY_WRITE: "copy"}


class GraphCommand(c.Structure):
    _fields_ = [("kind", U32), ("pd", U32), ("dst_pd", U32), ("arg_count", U32),
                ("id", U64), ("offset", U64), ("dst_id", U64), ("dst_offset", U64),
                ("bytes", U64), ("args", Arg * 16)]


class Report(c.Structure):
    _fields_ = [(name, U64) for name in (
        "h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes", "code_d2h_bytes", "allocations", "releases",
        "bindings", "launch_attempts", "launches", "waits", "alloc_ns", "upload_ns", "download_ns", "bind_ns",
        "launch_ns", "wait_ns",
    )] + [(name, U32) for name in (
        "pd_mask", "pending_mask", "ambiguous_mask", "pinned_mask", "failed", "closing", "pd", "operation",
    )] + [(name, I32) for name in ("status", "sdk", "release_status", "release_sdk")]


COUNTERS = tuple(name for name, field in Report._fields_ if field is U64)


class _ImageBinding(NamedTuple):
    handle: int
    engine: str
    digest: str
    pc: int
    abi: tuple[int, int, tuple[int, ...]]


class NativeError(RuntimeError):
    def __init__(self, operation, code, command_index=None):
        suffix = "" if command_index is None else f" at graph command {command_index}"
        super().__init__(f"native {operation} returned {code}{suffix}")
        self.code = code
        self.operation = operation
        self.command_index = command_index


class Native:
    image_type = Image
    graph_command_type = GraphCommand
    arg_slots = (U8 * 16)._length_

    def __init__(self, library, *, replay=False, overlap=False, sdnn=False, mixed=False):
        if overlap and not replay:
            raise ValueError("bridge overlap requires native replay")
        if mixed and not (sdnn and replay):
            raise ValueError("mixed engines require SDNN and native replay")
        self.lib = c.CDLL(str(library.resolve()))
        ptr = c.POINTER
        signatures = {
            "open": (ptr(Grant), c.c_size_t, ptr(Handle)),
            "alloc": (Handle, U32, U64, ptr(U64)),
            "bind": (Handle, U32, ptr(self.image_type), Handle, c.c_size_t, ptr(U64)),
            "upload": (Handle, U32, U64, U64, Handle, U64),
            "download": (Handle, U32, U64, U64, Handle, U64),
            "copy": (Handle, U32, U64, U64, U32, U64, U64, U64),
            "launch": (Handle, U32, U64, ptr(Arg), c.c_size_t),
            "validate_launch": (Handle, U32, U64, ptr(Arg), c.c_size_t),
            "wait": (Handle, U32),
            "report_state": (Handle, ptr(Report)),
            "close": (ptr(Handle),),
        }
        if replay:
            signatures.update(
                graph_prepare=(Handle, ptr(self.graph_command_type), c.c_size_t, ptr(U64), ptr(c.c_size_t)),
                graph_execute=(Handle, U64, ptr(c.c_size_t)),
            )
        if sdnn:
            signatures["bind_sd"] = signatures["bind"]
        self.functions = {}
        for name, args in signatures.items():
            function = getattr(self.lib, "k2rt_v04_" + name)
            function.argtypes = args
            function.restype = I32
            self.functions[name] = function
        if hasattr(self.lib, "k2rt_v04_matrix"):
            api = self.lib.k2rt_v04_matrix
            api.argtypes = (Handle,U32,ptr(Arg),c.c_size_t,U32)
            api.restype = I32
            self.functions["matrix"] = api
        self.extents = {}
        self.session = Handle()
        self.owner_thread = None
        self.buffers, self.kernels, self.launches = {}, {}, {}
        self.replay = replay
        self.overlap = overlap
        self.sdnn = sdnn
        self.mixed = mixed
        self.graphs, self._graph_sequence_ids = {}, {}
        self._graph_schedules = {}
        self.execution_calls = 0

    def call(self, name, *args):
        code = self.functions[name](*args)
        if code:
            raise NativeError(name, code)

    def open(self, grants):
        if self.mixed and any(os.environ.get(name) != "1" for name in
                              ("K2RT_V04_MIXED_ENGINES", "K2RT_V04_ENABLE_SDNN", "K2RT_V04_RESIDENT_IMAGES")):
            raise ValueError("mixed engines require explicit resident and SDNN opt-in")
        array = (Grant * len(grants))(*(Grant(**grant) for grant in grants))
        self.call("open", array, len(grants), c.byref(self.session))
        self.owner_thread = get_ident()
        self.open_epoch = object()
        self.data_allocations = 0
        self.buffers.clear()
        self.extents.clear()
        self.kernels.clear()
        self.launches.clear()
        self.graphs.clear()
        self._graph_sequence_ids.clear()
        self._graph_schedules.clear()
        self.execution_calls = 0

    def allocate(self, owner, slot, size):
        handle = U64()
        self.call("alloc", self.session, owner, size, c.byref(handle))
        # Replacing a logical slot does not free its old physical allocation.
        self.data_allocations += 1
        if self.replay and (owner, slot) in self.buffers:
            self.launches.clear()
            self.graphs.clear()
            self._graph_sequence_ids.clear()
            self._graph_schedules.clear()
        self.buffers[owner, slot] = handle.value
        self.extents[owner, slot] = size

    def bind(self, owner, kernel, spec, payload, *, engine="cl"):
        available = ("cl", "sdnn") if self.mixed else (("sdnn",) if self.sdnn else ("cl",))
        if engine not in available:
            raise ValueError("image engine does not match the process binding mode")
        digest = sha256(payload).hexdigest()
        if digest != spec["sha256"]:
            raise ValueError("image payload SHA-256 does not match its binding")
        pc = spec["pc"]
        abi = kernel.cluster_count, kernel.core_count, tuple(kernel.kinds)
        key = owner, kernel.symbol
        registration = self.kernels.get(key)
        if registration is not None:
            if (engine, digest, pc, abi) != (registration.engine, registration.digest, registration.pc, registration.abi):
                raise ValueError(f"conflicting image binding for PD {owner}: {kernel.symbol}")
            return
        handle = U64()
        clusters, cores, kinds = abi
        image = self.image_type(kernel.symbol.encode(), digest.encode(), pc, clusters, cores,
                                len(kinds), (U8 * self.arg_slots)(*kinds))
        self.call("bind_sd" if engine == "sdnn" else "bind", self.session, owner, c.byref(image),
                  c.c_char_p(payload), len(payload), c.byref(handle))
        self.kernels[key] = _ImageBinding(handle.value, engine, digest, pc, abi)

    def location(self, view):
        return view.owner, self.buffers[view.owner, view.allocation], view.offset

    def upload(self, view, data):
        if len(data) != view.size:
            raise ValueError("upload length does not match view")
        self.call("upload", self.session, *self.location(view), c.c_char_p(data), view.size)

    def download(self, view):
        data = (U8 * view.size)()
        self.call("download", self.session, *self.location(view), data, view.size)
        return bytes(data)

    def _launch_args(self, command):
        kernel = command.kernel
        fields = [Arg(self.location(arg)[1], arg.offset, arg.size, kind, 0) if kind == BUFFER
                  else Arg(arg, 0, 0, kind, 0)
                  for kind, arg in zip(kernel.kinds, command.arguments, strict=True)]
        array = (Arg * len(fields))(*fields)
        if kernel.symbol == "xdnn_i8_products":
            from compiler.v04.matrix import FC
            from compiler.v04.fold import PRODUCT
            from compiler.v04.stacked import PRODUCT as STACKED
            from compiler.v04.wide import PRODUCT as WIDE
            if kernel not in (FC, PRODUCT, STACKED, WIDE) or "matrix" not in self.functions:
                raise ValueError("unknown or unavailable matrix command")
            return self.session, command.owner, array, len(array), 0
        registration = self.kernels[command.owner, kernel.symbol]
        if (kernel.cluster_count, kernel.core_count, tuple(kernel.kinds)) != registration.abi:
            raise ValueError(f"launch ABI differs from the image binding for PD {command.owner}: {kernel.symbol}")
        return self.session, command.owner, registration.handle, array, len(array)

    def _check_copy(self, command):
        if command.source.owner == command.destination.owner or command.source.size != command.destination.size:
            raise ValueError("inconsistent bridge span")
        for view in (command.source, command.destination):
            check_view(view, self.extents)

    def _graph_prepare(self, commands):
        commands = tuple(commands)
        if not commands:
            return
        handle = self.graphs.get(commands)
        if handle is None:
            launches = {}
            schedule = overlap_schedule(commands) if self.overlap else None
            operations = schedule.operations if schedule else tuple((i, ORDINARY) for i in range(len(commands)))
            records = (self.graph_command_type * len(operations))()
            for (original_index, stage), record in zip(operations, records, strict=True):
                command = commands[original_index]
                if isinstance(command, Launch):
                    args = self.launches.get(command) or launches.get(command)
                    if args is None:
                        args = launches[command] = self._launch_args(command)
                    record.pd = command.owner
                    if command.kernel.symbol == "xdnn_i8_products":
                        if isinstance(command, AuxiliaryLaunch):
                            raise ValueError("auxiliary matrix library call")
                        record.kind = GRAPH_MATRIX
                        array = args[2]
                    else:
                        record.kind = GRAPH_AUX if isinstance(command, AuxiliaryLaunch) else GRAPH_LAUNCH
                        record.id, array = args[2:4]
                    record.arg_count = len(array)
                    record.args[:len(array)] = array
                elif isinstance(command, Copy):
                    self._check_copy(command)
                    record.kind = stage or GRAPH_COPY
                    record.pd, record.id, record.offset = self.location(command.source)
                    record.dst_pd, record.dst_id, record.dst_offset = self.location(command.destination)
                    record.bytes = command.source.size
                elif isinstance(command, Wait):
                    record.kind = GRAPH_WAIT
                    record.pd = command.owner
                else:
                    raise TypeError(f"unknown lowered command {command}")
            graph, failed_index = U64(), c.c_size_t()
            code = self.functions["graph_prepare"](self.session, records, len(records),
                                                   c.byref(graph), c.byref(failed_index))
            if code:
                index = failed_index.value
                if index < len(records):
                    raise NativeError(GRAPH_OPERATIONS[records[index].kind], code, operations[index][0])
                raise NativeError("graph_prepare", code)
            self.launches.update(launches)
            handle = self.graphs[commands] = graph.value
            if schedule:
                self._graph_schedules[handle] = schedule
        self._graph_sequence_ids[id(commands)] = commands, handle

    def prevalidate(self, commands):
        if self.replay:
            self._graph_prepare(commands)
            return
        for command in commands:
            if isinstance(command, Copy):
                self._check_copy(command)
            if isinstance(command, AuxiliaryLaunch):
                raise ValueError("a second lane requires native graph replay")
            if not isinstance(command, Launch) or command in self.launches:
                continue
            args = self._launch_args(command)
            if command.kernel.symbol == "xdnn_i8_products":
                self.call("matrix", *args[:-1], 1)
            else:
                self.call("validate_launch", *args)
            self.launches[command] = args

    def _graph_execute(self, commands):
        commands = tuple(commands)
        if not commands:
            return
        entry = self._graph_sequence_ids.get(id(commands))
        if entry is None:
            handle = self.graphs.get(commands)
            if handle is None:
                raise ValueError("command sequence was not prevalidated for replay")
        else:
            _, handle = entry
        failed_index = c.c_size_t()
        self.execution_calls += 1
        code = self.functions["graph_execute"](self.session, handle, c.byref(failed_index))
        if code:
            index = failed_index.value
            schedule = self._graph_schedules.get(handle)
            if schedule and index < len(schedule.operations):
                index = schedule.operations[index][0]
            if index < len(commands):
                raise NativeError(self._operation(commands[index]), code, index)
            raise NativeError("graph_execute", code)

    def graph_overlap_counts(self, commands):
        if not self.overlap:
            return {}
        return self._graph_schedules[self.graphs[tuple(commands)]].counts.copy()

    @staticmethod
    def _operation(command):
        if isinstance(command, Launch):
            return "matrix" if command.kernel.symbol == "xdnn_i8_products" else "launch"
        return "wait" if isinstance(command, Wait) else "copy"

    def execute(self, commands):
        if self.replay:
            self._graph_execute(commands)
            return
        for command in commands:
            if isinstance(command, Launch):
                operation = "matrix" if command.kernel.symbol == "xdnn_i8_products" else "launch"
                args = self.launches[command]
            elif isinstance(command, Wait):
                operation = "wait"
                args = self.session, command.owner
            elif isinstance(command, Copy):
                operation = "copy"
                args = self.session, *self.location(command.source), *self.location(command.destination), command.source.size
            else:
                raise TypeError(f"unknown lowered command {command}")
            self.execution_calls += 1
            self.call(operation, *args)

    def report(self):
        state = Report()
        self.call("report_state", self.session, c.byref(state))
        return {name: getattr(state, name) for name, _ in state._fields_}

    def close(self):
        code = self.functions["close"](c.byref(self.session))
        if not self.session:
            self.graphs.clear()
            self._graph_sequence_ids.clear()
            self._graph_schedules.clear()
        return code


def counter_delta(before, after):
    return {name: after[name] - before[name] for name in COUNTERS}

class HostIO(c.Structure):
    _fields_ = [("pd", U32), ("reserved", U32), ("id", U64), ("offset", U64),
                ("bytes", U64), ("host", Handle)]


class GraphCycle:
    """Prebind fixed physical spans. Only input host pointers change per call."""

    def __init__(self, native, commands, inputs, outputs):
        if not native.session or native.owner_thread != get_ident():
            raise RuntimeError("only the session owner may bind host endpoints")
        self.thread = native.owner_thread
        self.native = native
        self.session = native.session.value
        self.commands = commands
        self.graph = native.graphs[commands]
        self.api = native.lib.k2rt_v04_graph_cycle
        self.api.argtypes = (Handle, U64, c.POINTER(HostIO), c.c_size_t, c.c_size_t, c.POINTER(c.c_size_t))
        self.api.restype = I32
        self.index = c.c_size_t()
        self.sizes = tuple(v.size for v in inputs)
        self.results = tuple((U8 * v.size)() for v in outputs)
        self.io = (HostIO * (len(inputs) + len(outputs)))()
        for rec, view in zip(self.io, (*inputs, *outputs), strict=True):
            rec.pd, rec.id, rec.offset = native.location(view)
            rec.bytes = view.size
        for i, out in enumerate(self.results, len(inputs)):
            self.io[i].host = c.addressof(out)

    def __call__(self, data):
        if get_ident() != self.thread:
            raise RuntimeError("foreign request thread")
        if type(data) is not tuple or self.native.session.value != self.session or len(data) != len(self.sizes):
            raise ValueError("expired session or changed input count")
        for i, (blob, size) in enumerate(zip(data, self.sizes, strict=True)):
            if type(blob) is not bytes or len(blob) != size:
                raise ValueError("wrong host buffer extent")
            # The immutable input tuple owns the payload through synchronous return.
            self.io[i].host = c.cast(c.c_char_p(blob), Handle).value
        self.native.execution_calls += 1
        rc = self.api(self.native.session, self.graph, self.io, len(self.io), len(data), c.byref(self.index))
        if rc:
            raise NativeError("graph_cycle", rc, self.index.value)
        return tuple(map(bytes, self.results))
