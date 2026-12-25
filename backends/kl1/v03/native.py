"""Trusted-client bindings for the K2RT v0.3 Linux native session."""

import ctypes as c
import hashlib
import json
import math
import os
from pathlib import Path
import struct


U32, U64, I32, Handle = c.c_uint32, c.c_uint64, c.c_int32, c.c_void_p
K2RT_OK, K2RT_BUSY = 0, -3
VOCAB, CHUNK = 130560, 1024 * 1024
ENTRY_NAMES = tuple("k2rt_v03_" + k for k in (
    "rms", "add", "silu_mul", "rope_q", "rope_k_append", "cache_append",
    "attention_scores", "causal_softmax", "attention_values", "embed_q8",
    "gemv_q8", "gemm_q8",
))


class Range(c.Structure):
    _fields_ = [("offset", U64), ("bytes", U64), ("arena", U32)]


Arenas = (U64 * 4) * 2
Check = c.CFUNCTYPE(I32, Handle, U32, U64, U64)
Allocate = c.CFUNCTYPE(I32, Handle, U32, U64, c.POINTER(U64))
Release = c.CFUNCTYPE(I32, Handle, U32, U64)
Upload = c.CFUNCTYPE(I32, Handle, U64, Handle, U64)
Setup = c.CFUNCTYPE(I32, Handle, U32, U64, U64, U64)
Launch = c.CFUNCTYPE(I32, Handle, U32)
BufferWait = c.CFUNCTYPE(I32, Handle, U32)
Download = c.CFUNCTYPE(I32, Handle, U64, Handle, U64)
Destroy = c.CFUNCTYPE(I32, Handle)
Select = c.CFUNCTYPE(I32, Handle, U32)
CreateFunc = c.CFUNCTYPE(I32, c.POINTER(Handle), U64, U32, U32, U32, U64, c.c_char_p, c.c_bool)
Configure = c.CFUNCTYPE(I32, I32, I32, Handle)
Argument = c.CFUNCTYPE(I32, Handle, c.c_size_t, c.c_size_t)
FunctionCall = c.CFUNCTYPE(I32, Handle)


class Backend(c.Structure):
    _fields_ = [("major", U32), ("bytes", U32), ("pd", U32), ("reserved", U32),
                ("generation", U64), ("stream", U64), ("user", Handle), ("check", Check),
                ("alloc", Allocate), ("release", Release), ("upload", Upload),
                ("setup", Setup), ("launch", Launch), ("wait", BufferWait),
                ("download", Download), ("destroy", Destroy)]


class Xre(c.Structure):
    _fields_ = [("major", U32), ("bytes", U32), ("create_cl_func", CreateFunc),
                ("launch_config", Configure), ("launch_argument_set", Argument),
                ("launch_async", FunctionCall), ("wait", FunctionCall),
                ("retire_func", FunctionCall)]


class Domains(c.Structure):
    _fields_ = [("major", U32), ("bytes", U32), ("user", Handle), ("select", Select)]


class Image(c.Structure):
    _fields_ = [("pd", U32), ("entry", U32), ("payload_bytes", U32), ("pc", U32),
                ("generation", U64), ("stream", U64), ("payload_sha", c.c_char_p)]


class Report(c.Structure):
    _fields_ = [(k, U64) for k in (
        "accepted", "launches_attempted", "waits", "h2d_bytes", "d2h_bytes", "copy_bytes",
    )] + [(k, U32) for k in (
        "index", "operation", "pd", "pending_pd_mask", "launch_ambiguous", "failed", "closing",
    )] + [(k, I32) for k in ("first_status", "sdk", "drain_status", "release_status")]

    def as_dict(self):
        return {name: getattr(self, name) for name, _ in self._fields_}


class NativeError(RuntimeError):
    def __init__(self, operation, status):
        super().__init__(f"{operation} returned {status}")
        self.status = status


def pinned(path, expected_sha):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return data


def absolute_rope(tokens, past):
    """Return the MiniCPM profile's cos-then-sin FP32 rows at absolute positions."""
    import numpy as np

    if not 1 <= tokens <= 28 or past < 0 or tokens + past > 131072:
        raise ValueError("RoPE position range exceeds the profile")
    frequency = np.power(np.float32(5000000), -np.arange(0, 128, 2, dtype=np.float32) / 128)
    angle = np.arange(past, past + tokens, dtype=np.float32)[:, None] * frequency
    return np.concatenate((np.cos(angle), np.sin(angle)), axis=1).astype("<f4", copy=False).tobytes()


class Native:
    """Borrow an explicit provider. Keep callbacks and session on this thread."""
    def __init__(self, library):
        lib = self.lib = c.CDLL(str(Path(library).resolve()))
        pointer = c.POINTER
        signatures = {
            "session_create": (pointer(Xre), pointer(Domains), pointer(Handle)),
            "take_domain": (Handle, pointer(Backend)),
            "plan_decode": (c.c_char_p, c.c_size_t, c.c_char_p, pointer(Handle)),
            "plan_free": (Handle,),
            "plan_arenas": (Handle,),
            "alloc": (Handle, Arenas),
            "bind": (Handle, pointer(Image), c.c_char_p, c.c_size_t),
            "upload": (Handle, U32, Range, c.c_char_p),
            "download": (Handle, U32, Range, Handle),
            "submit": (Handle, Handle),
            "report_state": (Handle, pointer(Report)),
            "drain": (Handle,),
            "close": (pointer(Handle),),
        }
        for name, args in signatures.items():
            function = getattr(lib, "k2rt_v03_" + name)
            function.argtypes = args
            function.restype = {"plan_free": None, "plan_arenas": pointer(Arenas)}.get(name, I32)
            setattr(self, name, function)

    @staticmethod
    def require(operation, code):
        if code:
            raise NativeError(operation, code)

    def decode(self, data, trusted_sha):
        handle = Handle()
        self.require("plan_decode", self.plan_decode(data, len(data), trusted_sha.encode(), c.byref(handle)))
        return handle

    def state(self, session):
        report = Report()
        self.require("report_state", self.report_state(session, c.byref(report)))
        return report.as_dict()


def _range(values):
    arena, offset, size = values
    return Range(offset, size, arena)


def _bounded(arenas, pd, value, arena):
    a, off, size = value
    if a != arena or off < 0 or size < 1 or off + size > arenas[pd][a] or off % 64:
        raise ValueError(f"invalid arena view {pd}:{value}")
    return list(value)


def _one_view(step, name, arenas):
    matches = [(pd, _bounded(arenas, pd, views[name], 3))
               for pd, views in enumerate(step["io"]) if name in views]
    if len(matches) != 1:
        raise ValueError(f"ambiguous {name} view")
    return matches[0]


class Sequence:
    """Use a private fresh session and externally approved plan/image manifests."""
    def __init__(self, native, session, manifest, plan_sha, model_sha):
        self.native, self.session = native, session
        self.plans = []
        self.images_bound = self.weights_loaded = self.blocked = False
        self.index = self.committed = 0
        file = Path(manifest).resolve()
        spec = json.loads(pinned(file, plan_sha))
        if spec["schema"] != "k2rt.kl1.offline.v03" or spec["weights_sha256"] != model_sha:
            raise ValueError("wrong plan schema or model identity")
        self.model_sha = model_sha
        arenas = spec["arenas"]
        if len(arenas) != 2 or any(len(row) != 4 or any(n < 0 or n > 2**32 for n in row)
                                   for row in arenas):
            raise ValueError("invalid arena capacities")
        self.arenas = Arenas(*((U64 * 4)(*row) for row in arenas))
        steps, uses, prefix, history_layout = [], set(), 0, None
        weight_views, weight_intervals = [set(), set()], [[], []]
        for weight in spec["weights"].values():
            source, n = weight["file_offset"], weight["nbytes"]
            if source < 0 or n < 1 or not weight["destinations"]:
                raise ValueError("invalid source weight span")
            for pd, dest in weight["destinations"]:
                if pd not in (0, 1) or _bounded(arenas, pd, dest, 0)[2] != n:
                    raise ValueError("incorrect weight placement")
                weight_views[pd].add(tuple(dest))
                weight_intervals[pd].append((dest[1], dest[1] + dest[2]))
        for spans in weight_intervals:
            spans.sort()
            if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
                raise ValueError("overlapping constant spans")
        self.weights = sorted(spec["weights"].values(), key=lambda weight: weight["file_offset"])
        try:
            if not spec["steps"]:
                raise ValueError("empty sequence")
            for step in spec["steps"]:
                t, p = step["symbols"]["T"], step["symbols"]["P"]
                if t < 1 or t > 28 or p != prefix:
                    raise ValueError("sequence history disagrees with the committed prefix")
                prefix += t
                step_file = file.parent / step["file"]
                if step_file.parent != file.parent or step_file.name != step["file"]:
                    raise ValueError("invalid plan filename")
                data = pinned(step_file, step["sha256"])
                plan = native.decode(data, step["sha256"])
                self.plans.append(plan)
                actual = native.plan_arenas(plan).contents
                if [list(row) for row in actual] != arenas:
                    raise ValueError("different arena layout in plan")
                token = _one_view(step, "token_ids", arenas)
                logits = _one_view(step, "logits", arenas)
                rope = {pd: _bounded(arenas, pd, views["@rope"], 3)
                        for pd, views in enumerate(step["io"]) if "@rope" in views}
                history = {(pd, name): _bounded(arenas, pd, view, 1)
                           for pd, views in enumerate(step["io"]) for name, view in views.items()
                           if name.endswith((".k_cache", ".v_cache"))}
                if token[1][2] != ((4*t+63) & ~63) or logits[1][2] not in (4*VOCAB, 4*t*VOCAB) or not rope:
                    raise ValueError("invalid token, RoPE or logits extent")
                if any(view[2] != 512*t for view in rope.values()):
                    raise ValueError("invalid RoPE coefficient extent")
                layout = {key: tuple(view[:2]) for key, view in history.items()}
                if history_layout is not None and layout != history_layout:
                    raise ValueError("history arenas or offsets changed between steps")
                history_layout = layout
                command_history = set()
                lines = data.decode("ascii").splitlines()
                for line_index, line in enumerate(lines):
                    kind, *fields = line.split("\t")
                    if kind != "K":
                        continue
                    pd = int(fields[0])
                    name = fields[1]
                    uses.add((pd, name))
                    ptrs = [tuple(map(int, part[2:].split(":"))) for part in fields[2:] if part[0]=="P"]
                    args = [int(part[2:]) for part in fields[2:] if part[0]=="U"]
                    for ptr in ptrs:
                        if ptr[0] == 0 and ptr not in weight_views[pd]:
                            raise ValueError("kernel references an undeclared constant span")
                    if name.endswith("_q8"):
                        rows = 1 if line_index==len(lines)-1 and logits[1][2]==4*VOCAB else t
                        if args[-1] != rows:
                            raise ValueError("Q8 command row count disagrees with the sequence")
                        if name.endswith("embed_q8") and (pd, list(ptrs[1])) != token:
                            raise ValueError("embedding points at the wrong IDs")
                    else:
                        if args[0] != t or (len(args) == 2 and args[1] != p):
                            raise ValueError("command row count/history disagrees with the sequence")
                        if name.endswith(("rope_q", "rope_k_append")) and list(ptrs[-2]) != rope[pd]:
                            raise ValueError("RoPE kernel points at the wrong coefficients")
                        if name.endswith(("rope_k_append", "cache_append")):
                            command_history.add((pd, ptrs[-1]))
                if command_history != {(pd, tuple(view)) for (pd, _), view in history.items()}:
                    raise ValueError("history manifest disagrees with the kernel bindings")
                if any(view[2] != 1024*prefix for view in history.values()):
                    raise ValueError("incorrect committed history size")
                if (not line.startswith(f"K\t{logits[0]}\tk2rt_v03_gem") or
                    args[:2] != [VOCAB, 2048] or tuple(logits[1]) != ptrs[-1]):
                    raise ValueError("last launch does not produce the declared logits")
                steps.append((t, p, token, rope, logits, history))
        except BaseException:
            self.free_plans()
            raise
        self.steps, self.uses = steps, uses

    def free_plans(self):
        for plan in self.plans:
            self.native.plan_free(plan)
        self.plans.clear()

    def prepare_images(self, image_manifest, image_sha, domains):
        if self.blocked or self.images_bound:
            raise RuntimeError("sequence is already bound or retired")
        file = Path(image_manifest).resolve()
        catalog = json.loads(pinned(file, image_sha))
        if catalog["schema"] != "k2rt.kl1.offline.v03.images" or catalog["device_enabled"] is not False:
            raise ValueError("wrong image catalog")
        pending = []
        for pd, name in sorted(self.uses):
            entry = catalog["entries"][name]
            payload = pinned(file.parent / entry["path"], entry["sha256"])
            if entry["pc"] != 0 or entry["payload_bytes"] != len(payload):
                raise ValueError("wrong kernel image extent or entry address")
            generation, stream = domains[pd]
            policy = Image(pd, ENTRY_NAMES.index(name), len(payload), 0, generation, stream,
                           entry["sha256"].encode())
            pending.append((policy, payload))
        self.blocked = True
        self.native.require("alloc", self.native.alloc(self.session, self.arenas))
        for policy, payload in pending:
            self.native.require("bind", self.native.bind(self.session, c.byref(policy), payload, len(payload)))
        self.images_bound, self.blocked = True, False

    def upload(self, pd, view, data):
        if len(data) != view[2]:
            raise ValueError("upload extent differs from plan")
        self.native.require("upload", self.native.upload(self.session, pd, _range(view), data))

    def download(self, pd, view):
        result = c.create_string_buffer(view[2])
        self.native.require("download", self.native.download(self.session, pd, _range(view), result))
        return result.raw

    def load_model(self, path):
        if self.blocked or not self.images_bound or self.weights_loaded:
            raise RuntimeError("sequence is unbound, retired or already loaded")
        with open(path, "rb") as model:
            identity = os.fstat(model.fileno())
            digest = hashlib.sha256()
            for block in iter(lambda: model.read(CHUNK), b""):
                digest.update(block)
            if digest.hexdigest() != self.model_sha:
                raise ValueError("weight artifact SHA-256 mismatch")
            if any(w["file_offset"] + w["nbytes"] > identity.st_size for w in self.weights):
                raise ValueError("weight span exceeds the artifact")
            self.blocked = True
            for weight in self.weights:
                model.seek(weight["file_offset"])
                for offset in range(0, weight["nbytes"], CHUNK):
                    count = min(CHUNK, weight["nbytes"]-offset)
                    data = model.read(count)
                    for pd, (arena, dst, _) in weight["destinations"]:
                        self.upload(pd, [arena, dst+offset, count], data)
            actual = os.fstat(model.fileno())
            if (identity.st_size, identity.st_ctime_ns, identity.st_mtime_ns) != (
                actual.st_size, actual.st_ctime_ns, actual.st_mtime_ns,
            ):
                raise ValueError("weight artifact changed during upload")
        self.weights_loaded, self.blocked = True, False

    def append(self, tokens, coefficients=None, output="last"):
        if self.blocked or not self.weights_loaded or self.index >= len(self.plans):
            raise RuntimeError("sequence is unready, retired or fully consumed")
        t, p, token, rope, logits, history = self.steps[self.index]
        if p != self.committed or len(tokens) != t or any(type(i) is not int or not 0 <= i < VOCAB for i in tokens):
            raise ValueError("token IDs or committed history disagree with the plan")
        if coefficients is None:
            coefficients = absolute_rope(t, p)
        if len(coefficients) != 512*t or any(not math.isfinite(v[0]) or abs(v[0]) > 1
                                                for v in struct.iter_unpack("<f", coefficients)):
            raise ValueError("expected finite little-endian FP32 RoPE pair coefficients")
        if output not in ("last", "all", "with_history"):
            raise ValueError("unknown output selection")
        if output != "last" and logits[1][2] != 4*t*VOCAB:
            raise ValueError("the plan only materializes last-token logits")
        coefficients = bytes(coefficients)
        ids = struct.pack(f"<{t}I", *tokens).ljust(token[1][2], b"\0")
        self.blocked = True
        self.upload(*token, ids)
        for pd, view in rope.items():
            self.upload(pd, view, coefficients)
        self.native.require("submit", self.native.submit(self.session, self.plans[self.index]))
        self.committed += t
        self.index += 1
        pd, view = logits
        if output == "last":
            a, off, n = view
            view = [a, off+n-4*VOCAB, 4*VOCAB]
        result = self.download(pd, view)
        if output == "with_history":
            result = {"logits": result, "history": {
                name: self.download(state_pd, state_view) for (state_pd, name), state_view in history.items()
            }}
        self.blocked = False
        return result
