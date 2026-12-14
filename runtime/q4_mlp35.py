# SPDX-License-Identifier: Apache-2.0
"""Explicit resident M1 Q4_0 MLP on one admitted K200 physical domain."""

from dataclasses import dataclass
import ctypes as c
from hashlib import sha256
from itertools import count
import json
import os
from os import getpid
from pathlib import Path
import re
from stat import S_ISREG
from struct import iter_unpack, unpack_from
from threading import get_ident
from types import MappingProxyType

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, View, Wait, check_launch
from tensor.kl1_hpc_mlp32 import lower

from .native import Arg, GraphCommand, GraphCycle, Handle, I32, Image, Native, U8, U32 as CU32, U64


H, I = lower.H, lower.I
CONTRACT = lower.CONTRACT
COMMUNITY_CONTRACT = CONTRACT + ".community-h"
DESIGN = Path(lower.__file__).with_name("design.json")
SHAPE = (1, H, I)
X_BYTES = H * 4
WEIGHT_NAMES = ("gw", "gs", "uw", "us", "dw", "ds")
SD17_ATTESTATION = 0x4D4C5011
MEASURED_NATIVE_SHA = "c9ba3811e6b3291143d6a2f835883aab22db8b3281142ba901548bfe0a80c304"
GUARD = bytes([0xA5]) * lower.GUARD
PARAM_POISON = b"\xff" * 64
Y_POISON = b"\xff" * X_BYTES
_SERIAL = count(1)
_F16_NONFINITE = bytes(int(b & 0x7C == 0x7C) for b in range(256))
_MIB = 1 << 20


@dataclass(frozen=True)
class ImageSpec:
    digest: str
    extent: int
    symbol: str
    engine: str
    pc: int
    clusters: int
    cores: int


# Frozen GU34 upstream max, main and residual loader identities.
_SHORT = (
    ("max", ImageSpec("84b6ad2c0d68a81cf460188b368fc8ff69d206cbb43192aac1ce5c17b6c54651", 1280,
                      "_Z12quant_max_64PjPKvii", "cl", 0, 4, 16),
     ("h0", "x", H, 0)),
    ("old_main", ImageSpec("d16984f4cb42acc9eccc6226317ae96edb5d09c21880efd0a8a59f21a479c135", 2304,
                           "_Z21quant_main_compact_64PaPfPjPKvPKjii", "cl", 0, 4, 16),
     ("hq", "hr", "h1", "x", "h0", H, 0)),
    ("old_residual", ImageSpec("8fb5e2dc5f87e63e817431c97b8077e218380171ce7e4556e549b6351a1cea2d", 2304,
                               "_Z25quant_residual_compact_64PaPfPKfPKjS4_i", "cl", 0, 4, 16),
     ("hq", "hparams", "hr", "h0", "h1", H)),
)


@dataclass(frozen=True)
class Program:
    commands: tuple
    allocations: MappingProxyType
    data: MappingProxyType
    images: MappingProxyType


def program(pd, *, gate_encoder="act37"):
    """Lower the admitted shape with one common code stream and a terminal wait."""
    if gate_encoder not in ("community", "act37"):
        raise ValueError("unknown Gate/Up encoder")
    frozen = DESIGN.read_bytes()
    if sha256(frozen).hexdigest() != lower.BASE:
        raise ValueError("MLP design identity mismatch")
    design = json.loads(frozen)
    records = design["images"]
    local = lower.plan(frozen, pd=pd, rank=None, contract=CONTRACT,
                       images={role: record["loader_sha256"] for role, record in records.items()})
    (commands,) = local.segments
    images = {
        role: ImageSpec(item["loader_sha256"], item["loader_bytes"], item["symbol"], item["engine"],
                        item["pc"], item["clusters"], item["cores"])
        for role, item in records.items()
    }
    if gate_encoder == "community":
        short = []
        capacities = {(view.owner, view.allocation): view.size for view in local.objects.values()}
        for role, image, fields in _SHORT:
            launch = _short_launch(pd, role, image, fields, local.data)
            check_launch(launch, launch.kernel, capacities)
            short.append(launch)
            images[role] = image
        commands = (*short, *commands[3:])
    if len(commands) != 14 or commands[-1] != Wait(pd):
        raise RuntimeError("MLP command inventory changed")
    return Program(commands, MappingProxyType(local.objects), MappingProxyType(local.data), MappingProxyType(images))


def _short_launch(pd, role, image, fields, data):
    values = tuple(data[field] if type(field) is str else field for field in fields)
    scalars = tuple(field for field in fields if type(field) is int)
    lengths = tuple(data[field].size for field in fields if type(field) is str)

    def spans(given):
        if given != scalars:
            raise ValueError("unexpected community encoder arguments")
        return lengths

    kinds = tuple(BUFFER if type(field) is str else U32 for field in fields)
    kernel = Kernel(Signature("mlp35", (), (role,)), image.symbol, kinds, image.clusters,
                    image.cores, frozenset(("kl1.cl",)), spans, pointer_alignment=lower.GUARD)
    return Launch(pd, kernel, values)


class _Image17(c.Structure):
    _fields_ = [*Image._fields_[:-1], ("kinds", U8 * 17)]


class _GraphCommand17(c.Structure):
    _fields_ = [*GraphCommand._fields_[:-1], ("args", Arg * 17)]


def _check_layout():
    if (c.sizeof(Arg), c.sizeof(_Image17), c.sizeof(_GraphCommand17), _GraphCommand17.args.offset) != (32, 56, 600, 56):
        raise RuntimeError("incompatible SD17 native layout")


class _SD17Native(Native):
    image_type = _Image17
    graph_command_type = _GraphCommand17
    arg_slots = 17

    def __init__(self, library):
        _check_layout()
        super().__init__(library, replay=True, sdnn=True, mixed=True)

    def verify_abi(self, digest):
        if digest != MEASURED_NATIVE_SHA:
            attestation = getattr(self.lib, "k2rt_v04_mlp35_abi", None)
            if attestation is None:
                raise ValueError("native provider is missing the SD17 MLP ABI attestation")
            attestation.argtypes, attestation.restype = (), CU32
            if attestation() != SD17_ATTESTATION:
                raise ValueError("incompatible native provider MLP ABI attestation")
        probe = getattr(self.lib, "k2rt_v04_probe_aperture", None)
        if probe is None:
            raise ValueError("native provider is missing the allocation aperture check")
        probe.argtypes = (Handle, CU32, U64, U64, c.POINTER(U64))
        probe.restype = I32
        self.functions["probe_aperture"] = probe

    def aperture(self, view):
        owner, handle, offset = self.location(view)
        if offset:
            raise ValueError("aperture check requires the whole allocation")
        address = U64()
        self.call("probe_aperture", self.session, owner, handle, view.size, c.byref(address))
        return address.value


@dataclass(frozen=True)
class _Library:
    path: Path
    digest: str

    def file_identity(self):
        with self.path.open("rb") as stream:
            first = os.fstat(stream.fileno())
            if not S_ISREG(first.st_mode):
                raise ValueError("expected a regular file")
            h = sha256()
            for block in iter(lambda: stream.read(1 << 20), b""):
                h.update(block)
            if h.hexdigest() != self.digest:
                raise ValueError(f"native provider identity mismatch: {self.path.name}")
            last = os.fstat(stream.fileno())
        names = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
        identity = tuple(getattr(first, key) for key in names)
        if identity != tuple(getattr(last, key) for key in names):
            raise ValueError(f"native library changed during hashing: {self.path.name}")
        return identity


_SONAMES = {"native": "libk2rt-v04-native.so", "owner": "libk2rt.so", "xre": "libxpurt.so"}
_SYMBOLS = {"native": ("k2rt_v04_open", "k2rt_v04_graph_cycle"), "owner": ("k2rt_buffer_get_api",),
            "xre": ("xpu_launch_async", "xpu_wait")}


def _device_pair(device):
    return os.major(device), os.minor(device)


def _proc_maps():
    return Path("/proc/self/maps").read_text(encoding="utf-8", errors="surrogateescape")


def _bound_addresses(native):
    return {role: tuple(c.cast(getattr(native.lib, symbol), Handle).value for symbol in symbols)
            for role, symbols in _SYMBOLS.items()}


def _verify_mapped_stack(native, libraries, initial):
    ranges = {role: [] for role in libraries}
    for line in _proc_maps().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or "x" not in fields[1] or not Path(fields[5]).is_absolute():
            continue
        path = fields[5]
        filename = Path(path.removesuffix(" (deleted)")).name
        for role, library in libraries.items():
            soname = _SONAMES[role]
            if filename in (library.path.name, soname) or filename.startswith(soname + "."):
                span = tuple(int(part, 16) for part in fields[0].split("-"))
                device = tuple(int(part, 16) for part in fields[3].split(":"))
                ranges[role].append((span, (path, device, int(fields[4]))))
    addresses = _bound_addresses(native)
    for role, library in libraries.items():
        identity = library.file_identity()
        expected = (str(library.path), _device_pair(identity[0]), identity[1])
        if (identity != initial[role] or {entry for _, entry in ranges[role]} != {expected}
                or any(not addr or not any(begin <= addr < end for (begin, end), _ in ranges[role])
                       for addr in addresses[role])):
            raise ValueError(f"native mapped library identity mismatch: {role}")


def _checked_grant(grant):
    grant = dict(grant)
    limits = dict(pd=2, ordinal=1 << 31, generation=1 << 64, pci=1 << 32, model=1 << 64)
    if (grant.keys() != limits.keys() or any(type(grant[k]) is not int or not 0 <= grant[k] < n
                                           for k, n in limits.items()) or not grant["generation"]):
        raise ValueError("invalid physical domain grant")
    return grant


def _checked_images(images, specs):
    images = dict(images)
    if images.keys() != specs.keys():
        raise ValueError("incomplete or unexpected MLP image set")
    for role, image in specs.items():
        payload = images[role]
        if type(payload) is not bytes or len(payload) != image.extent or sha256(payload).hexdigest() != image.digest:
            raise ValueError(f"invalid MLP loader image {role}")
    return images


def _checked_weights(weights, data):
    weights = dict(weights)
    if weights.keys() != set(WEIGHT_NAMES):
        raise ValueError("expected Gate, Up and Down in packed N32 Q4_0 format")
    for name, blob in weights.items():
        if type(blob) is not bytes or len(blob) != data[name].size:
            raise ValueError(f"incorrect packed Q4_0 extent for {name}")
        if name.endswith("s") and b"\1" in blob[1::2].translate(_F16_NONFINITE):
            raise ValueError(f"nonfinite FP16 weight scale in {name}")
    return weights


def _check_apertures(native, allocations):
    ranges = []
    handles = set()
    for view in allocations.values():
        handle = native.location(view)[1]
        base = native.aperture(view)
        end = base + view.size
        if (not handle or handle in handles or base <= 0 or base % lower.GUARD or end > 1 << 36
                or (base & 0xFFFFFFFF) + view.size > 1 << 32):
            raise RuntimeError("invalid or aliased native MLP allocation aperture")
        handles.add(handle)
        ranges.append((base, end))
    ranges.sort()
    if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
        raise RuntimeError("overlapping native MLP allocation apertures")


def _binding(native, pd, commands, images, payloads):
    kernels = {op.kernel.symbol: op.kernel for op in commands if isinstance(op, Launch)}
    handles = set()
    for role, image in images.items():
        kernel = kernels[image.symbol]
        spec = {"sha256": image.digest, "pc": image.pc}
        native.bind(pd, kernel, spec, payloads[role], engine=image.engine)
        got = native.kernels[pd, image.symbol]
        expected = (image.clusters, image.cores, kernel.kinds)
        if ((got.engine, got.digest, got.pc, got.abi) != (image.engine, image.digest, image.pc, expected)
                or not got.handle or got.handle in handles):
            raise RuntimeError("invalid or aliased native MLP image registration")
        handles.add(got.handle)


def _checked_activation(x):
    if type(x) is not bytes or len(x) != X_BYTES:
        raise ValueError("MLP input must be one 3584-element little-endian FP32 row")
    # Both encoders use a global magnitude and two reciprocal quantization scales.
    peak = max(word & 0x7FFFFFFF for (word,) in iter_unpack("<I", x))
    if peak and not 0x02FE0001 <= peak <= 0x7F7FFFFE:
        raise ValueError("MLP input peak is outside the W13 activation range")


def _checked_result(y, hparams, iparams, gate_encoder):
    if len(hparams) != 64 or len(iparams) != 64:
        raise RuntimeError("MLP returned incomplete activation parameters")
    act37 = (("Gate/Up", hparams), ("Down", iparams)) if gate_encoder == "act37" else (("Down", iparams),)
    for stage, raw in act37:
        status, = unpack_from("<I", raw, 16)
        if status:
            raise RuntimeError(f"MLP {stage} ACT37 activation encoding failed with status {status}")
        if any(raw[20:]):
            raise RuntimeError(f"MLP {stage} ACT37 parameter tail is nonzero")
    if (len(y) != X_BYTES or any(word & 0x7F800000 == 0x7F800000 for (word,) in iter_unpack("<I", y))):
        raise RuntimeError("MLP returned an incomplete or nonfinite FP32 row")
    for raw in (hparams, iparams):
        if any(not 0 < word < 0x7F800000 for word in unpack_from("<4I", raw)):
            raise RuntimeError("MLP activation encoding failed")


class Q4MLPSession:
    """One resident set of packed weights on one exclusive grant and one thread.

    The controlling worker must retain the grant through process retirement.
    Resident device functions may outlive native session close.
    """

    shape = SHAPE
    input_format = output_format = "f32le"

    def __init__(self, native_path, native_sha256, grant, images, packed_weights, *,
                 owner_path, owner_sha256, xre_path, xre_sha256, gate_encoder="act37"):
        self._grant = _checked_grant(grant)
        self._pd = self._grant["pd"]
        self._gate_encoder = gate_encoder
        self._program = program(self.pd, gate_encoder=gate_encoder)
        self._images = _checked_images(images, self._program.images)
        self._weights = _checked_weights(packed_weights, self._program.data)
        self._weight_digests = MappingProxyType({k: sha256(v).hexdigest() for k, v in self._weights.items()})
        self._image_digests = MappingProxyType({k: v.digest for k, v in self._program.images.items()})
        pins = {"native": (native_path, native_sha256), "owner": (owner_path, owner_sha256),
                "xre": (xre_path, xre_sha256)}
        if any(type(pin) is not str or re.fullmatch("[0-9a-f]{64}", pin) is None for _, pin in pins.values()):
            raise ValueError("three externally pinned native stack identities are required")
        self._libraries = {role: _Library(Path(path).resolve(), pin) for role, (path, pin) in pins.items()}
        if len({library.path for library in self._libraries.values()}) != 3:
            raise ValueError("native stack files must be distinct")
        self._stack_digests = MappingProxyType({role: library.digest for role, library in self._libraries.items()})
        self._owner_label = f"pd{self.pd}:g{self._grant['generation']}:{getpid()}:{next(_SERIAL)}"
        self.allocation_bytes = sum(v.size for v in self._program.allocations.values())
        self.code_bytes = sum(i.extent for i in self._program.images.values())
        # Budget conservatively by rounding each allocation to 2 MiB and reserving the resident code-pool ceiling.
        self.resident_bytes = sum((v.size + 2 * _MIB - 1) // (2 * _MIB) * (2 * _MIB)
                                  for v in self._program.allocations.values()) + 16 * _MIB
        self._state = "new"
        self._native = self._cycle = self._owner = None
        self._requests_completed = 0
        self._verified_storage = False
        self.retirement_required = False

    @property
    def pd(self):
        return self._pd

    @property
    def gate_encoder(self):
        return self._gate_encoder

    @property
    def contract(self):
        return COMMUNITY_CONTRACT if self.gate_encoder == "community" else CONTRACT

    @property
    def owner_label(self):
        return self._owner_label

    @property
    def weights_sha256(self):
        return self._weight_digests

    @property
    def image_sha256(self):
        return self._image_digests

    @property
    def program_sha256(self):
        """Price the concrete argument stream, fence, code and cycle I/O together."""
        from compiler.portfolio import digest
        commands = tuple((cmd.owner, cmd.kernel.symbol, cmd.kernel.kinds, cmd.arguments)
                         if isinstance(cmd, Launch) else ("wait", cmd.owner)
                         for cmd in self._program.commands)
        return digest((commands, dict(self._program.images), dict(self._program.allocations),
                       ("x", "y", "hparams", "iparams"), ("y", "hparams", "iparams"),
                       sha256(GUARD + Y_POISON + PARAM_POISON).hexdigest()))

    @property
    def native_sha256(self):
        return self.stack_sha256["native"]

    @property
    def stack_sha256(self):
        return self._stack_digests

    @property
    def storage_verified(self):
        return self.live and self._verified_storage

    @property
    def unopened(self):
        return self._state == "new"

    @property
    def live(self):
        return self._state == "ready" and self._owner == (getpid(), get_ident())

    def __enter__(self):
        if self._state != "new":
            raise ValueError("invalid MLP session state")
        initial = {role: library.file_identity() for role, library in self._libraries.items()}
        if len({identity[:2] for identity in initial.values()}) != 3:
            raise ValueError("native stack binaries alias")
        self._owner = (getpid(), get_ident())
        self._state = "opening"
        try:
            native = self._native = _SD17Native(self._libraries["native"].path)
            _verify_mapped_stack(native, self._libraries, initial)
            native.verify_abi(self.native_sha256)
            native.open((self._grant,))
            self.retirement_required = True
            allocs, data = self._program.allocations, self._program.data
            for view in allocs.values():
                native.allocate(self.pd, view.allocation, view.size)
            _check_apertures(native, allocs)
            _binding(native, self.pd, self._program.commands, self._program.images, self._images)
            native.prevalidate(self._program.commands)
            for name, view in allocs.items():
                payload = self._weights[name] if name in self._weights else bytes(data[name].size)
                if name == "iq" or (name == "hq" and self.gate_encoder == "act37"):
                    payload = payload[:-1024] + bytes([0xff])*1024
                native.upload(view, GUARD + payload + GUARD)
            io = tuple(data[name] for name in ("y", "hparams", "iparams"))
            self._cycle = GraphCycle(native, self._program.commands, (data["x"], *io), io)
            self._report = self._ready_report()
            if (self._report["h2d_bytes"] != self.allocation_bytes
                    or self._report["bindings"] != len(self._program.images)
                    or self._report["code_h2d_bytes"] != self._report["code_d2h_bytes"]
                    or self._report["code_h2d_bytes"] > self.code_bytes
                    or any(self._report[k] for k in ("d2h_bytes", "copy_bytes", "launch_attempts", "launches", "waits"))):
                raise RuntimeError("native MLP setup transfers or registrations changed")
        except BaseException:
            self.close()
            raise
        self._state = "ready"
        return self

    def _ready_report(self):
        report = self._native.report()
        mask = 1 << self.pd
        if (report["pd_mask"] != mask or report["pinned_mask"] != mask
                or any(report[k] for k in ("pending_mask", "ambiguous_mask", "failed", "closing", "status"))):
            raise RuntimeError("native MLP owner is no longer ready")
        return report

    def request(self, x_f32_le):
        """Upload one input, replay 13 launches and wait once before reading the FP32 result."""
        if not self.live:
            raise RuntimeError("MLP session is unavailable to this owner thread")
        _checked_activation(x_f32_le)
        self._state = "running"
        try:
            y, hp, ip = self._cycle((x_f32_le, Y_POISON, PARAM_POISON, PARAM_POISON))
            current = self._ready_report()
            increments = dict(launch_attempts=13, launches=13, waits=1, h2d_bytes=2 * X_BYTES + 128,
                              d2h_bytes=X_BYTES + 128, copy_bytes=0, allocations=0, releases=0,
                              bindings=0, code_h2d_bytes=0, code_d2h_bytes=0)
            self._check_counts(current, increments)
            _checked_result(y, hp, ip, self.gate_encoder)
            self._report = current
        except BaseException:
            self.close()
            raise
        self._state = "ready"
        self._requests_completed += 1
        return y

    def _check_counts(self, current, increments):
        counter_names = ("launch_attempts", "launches", "waits", "h2d_bytes", "d2h_bytes", "copy_bytes",
                         "allocations", "releases", "bindings", "code_h2d_bytes", "code_d2h_bytes")
        if any(current[k] - self._report[k] != increments.get(k, 0) for k in counter_names):
            raise RuntimeError("native MLP launch, wait or transfer counts changed")

    def verify_storage(self):
        """Qualify all allocation guards and immutable weights outside request timing."""
        if not self.live:
            raise RuntimeError("MLP session is unavailable to this owner thread")
        self._state = "qualifying"
        try:
            download = self._native.download
            guarded = self._program.allocations
            for name, view in guarded.items():
                for offset in (0, view.size - lower.GUARD):
                    if download(View(view.owner, view.allocation, offset, lower.GUARD)) != GUARD:
                        raise RuntimeError(f"native MLP allocation guard changed: {name}")
            observed, transferred = {}, len(guarded) * 2 * lower.GUARD
            for name, expected in self.weights_sha256.items():
                view = self._program.data[name]
                digest = sha256()
                for offset in range(0, view.size, _MIB):
                    size = min(_MIB, view.size - offset)
                    block = download(View(view.owner, view.allocation, view.offset + offset, size))
                    if len(block) != size:
                        raise RuntimeError(f"short native MLP weight readback: {name}")
                    digest.update(block)
                observed[name] = digest.hexdigest()
                if observed[name] != expected:
                    raise RuntimeError(f"native MLP immutable weight changed: {name}")
                transferred += view.size
            tails = ()
            if self._requests_completed:
                tails = ("hq", "iq") if self.gate_encoder == "act37" else ("iq",)
                for name in tails:
                    view = self._program.data[name]
                    tail_size = 1024
                    if download(View(view.owner, view.allocation, view.offset + view.size - tail_size, tail_size)) != bytes(tail_size):
                        raise RuntimeError(f"native MLP ACT37 quantization tail changed: {name}")
                    transferred += tail_size
            current = self._ready_report()
            self._check_counts(current, {"d2h_bytes": transferred})
            self._report = current
        except BaseException:
            self.close()
            raise
        self._state = "ready"
        self._verified_storage = True
        return {"guards_checked": len(guarded) * 2, "weights_sha256": observed,
                "act37_zero_tails": tails, "d2h_bytes": transferred}

    def close(self):
        if self._owner is not None and self._owner != (getpid(), get_ident()):
            raise RuntimeError("only the MLP owner thread may close the session")
        if self._state == "retained":
            raise RuntimeError("native MLP owner retained; keep the grant and inspect device health")
        native = self._native
        self._state = "closed"
        self._cycle = None
        if native is not None and native.session:
            self.retirement_required = True
            self._state = "retained"
            if native.close() or native.session:
                raise RuntimeError("native MLP owner retained; keep the grant and inspect device health")
            self._state = "closed"

    def __exit__(self, error_type, *_):
        if self._state != "retained" or error_type is None:
            self.close()
