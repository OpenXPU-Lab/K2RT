# SPDX-License-Identifier: Apache-2.0
"""Borrow one admitted W8A16 session for a serial mixed graph."""

import ctypes as c
from dataclasses import dataclass, replace
from hashlib import sha256
import os
from pathlib import Path
import re
import stat
from threading import get_native_id
from time import monotonic_ns

from .execution_audit22 import Audit22, ExecutionEvent, NativeStats, Placement, observe_native_call


_P, _I, _U = c.c_void_p, c.c_int, c.c_uint64
_POOL_FIELDS = ("owner generation stream capacity free_bytes largest_free pinned_bytes deferred_bytes "
                "peak_bytes requests granted reused resident_hits backing_allocs h2d_bytes d2h_bytes")
_W8_FIELDS = ("uploads weight_bytes linear gated submit_ns wait_ns waits upload_calls download_calls "
              "upload_ns download_ns")


class _Stats(c.Structure):
    _fields_ = ([(name, _U) for name in _POOL_FIELDS.split()]
                + [("pd", c.c_uint32), ("failed", c.c_uint32)]
                + [(name, _U) for name in _W8_FIELDS.split()])


@dataclass(frozen=True)
class FP16Host:
    """Two-dimensional, contiguous native FP16 storage for stdlib callers."""

    rows: int
    columns: int
    data: bytes

    def __post_init__(self):
        if (type(self.rows) is not int or self.rows <= 0 or type(self.columns) is not int
                or self.columns <= 0 or type(self.data) is not bytes or len(self.data) != 2 * self.rows * self.columns):
            raise ValueError("invalid contiguous FP16 host storage")

    @property
    def shape(self):
        return self.rows, self.columns


class W8BindingError(RuntimeError):
    """The borrowed native call could not be attested."""


@dataclass(frozen=True)
class OpenIdentity:
    implementation: str
    owner: str
    pid: int
    tid: int
    pd: int
    pool: tuple
    host_corr: bool
    environment: str
    open_log_sha256: str
    open_log_span: tuple


@dataclass(frozen=True)
class UploadedWeight:
    id: int
    n: int
    k: int
    matrix_sha256: str
    scales_sha256: str


@dataclass(frozen=True)
class BoundWeights:
    session: OpenIdentity
    weights: tuple[UploadedWeight, ...]


def _bind(library, name, *args):
    fn = getattr(library, "k2rt_w8_" + name + "_v1")
    fn.argtypes = list(args)
    fn.restype = _I
    return fn


def _label(value):
    return isinstance(value, str) and bool(value.strip())


def _md(data):
    return sha256(data).hexdigest()


def _pool(stats):
    return stats.owner, stats.generation, stats.stream


def _pid_tid():
    return os.getpid(), get_native_id()


def _native_environment():
    libc = c.CDLL(None)
    getenv = libc.getenv
    getenv.argtypes, getenv.restype = [c.c_char_p], c.c_char_p
    raw = getenv(b"K2RT_W8_HOST_CORR")
    if raw not in (None, b"0", b"1"):
        raise W8BindingError("owner must establish an explicit supported host-correction environment")
    return "unset" if raw is None else raw.decode("ascii")


def _open_log(stream, call):
    descriptor = os.fstat(2)
    source = os.fstat(stream.fileno())
    identity = source.st_dev, source.st_ino
    if (not stat.S_ISREG(source.st_mode)
            or identity != (descriptor.st_dev, descriptor.st_ino)):
        raise W8BindingError("dedicated owner's stderr must already target the supplied regular log")
    start = source.st_size
    rc = call()
    stop = os.fstat(stream.fileno()).st_size
    descriptor = os.fstat(2)
    if stop < start or identity != (descriptor.st_dev, descriptor.st_ino):
        raise W8BindingError("owner opening log changed during capture")
    stream.seek(start)
    data = stream.read(stop - start)
    if len(data) != stop - start:
        raise W8BindingError("owner opening log changed during capture")
    return rc, (start, stop), data


_LEASE_TOKEN = object()


class W8Lease:
    """Open and upload in the graph's already-authorized, dedicated owner.

    Direct ABI access belongs to this lease until the caller closes it. The
    owner's launcher directs stderr to a fresh regular file before Python
    starts and selects the correction environment before loading the DSO.

    Example in that owner process::

        lease = W8Lease.open(path, implementation=provider_sha, owner="worker-a",
                             pd=1, arena_bytes=128 << 20, stderr_log=opened_log_path)
        weight = lease.upload(1, n, k, int8_bytes, float32_absmax_bytes)
        bind = W8Binding(lease, first=1, n=n, k=k)
        bind.attest(provider_sha, ((weight.matrix_sha256, weight.scales_sha256),))
        # Run audited graph calls, then explicitly invoke lease.close().
    """

    def __init__(self, token, library, owner, pd):
        if token is not _LEASE_TOKEN:
            raise ValueError("W8 lease must originate from its native open path")
        self._library = library
        self._owner, self._pd = owner, pd
        self._thread = _pid_tid()
        self._handle = _P()
        self._weights = {}
        self._poisoned = False
        self._identity = None
        self._close = _bind(library, "close", c.POINTER(_P))
        self._get_stats = _bind(library, "stats_get", _P, c.POINTER(_Stats))
        self._put = _bind(library, "weight", _P, _I, _P, _P, _I, _I)

    @classmethod
    def open(cls, path, *, implementation, owner, pd, arena_bytes, stderr_log):
        if (not isinstance(implementation, str) or re.fullmatch("[0-9a-f]{64}", implementation) is None
                or not _label(owner) or type(pd) is not int or pd not in (0, 1)
                or type(arena_bytes) is not int or not 0 < arena_bytes < 2**64 or arena_bytes % 256):
            raise ValueError("invalid measured provider identity or W8 lease parameters")
        native = Path(path).resolve(strict=True)
        with native.open("rb") as stream:
            if _file_sha256(stream) != implementation:
                raise W8BindingError("W8 provider does not match the admitted binary SHA-256")
        library = c.CDLL(str(native))
        if hasattr(library, "k2rt_mock_only"):
            raise W8BindingError("mock W8 provider cannot open an attested lease")
        with native.open("rb") as stream:
            if _file_sha256(stream) != implementation:
                raise W8BindingError("W8 provider changed during native loading")
        lease = cls(_LEASE_TOKEN, library, owner, pd)
        opened = _bind(library, "open", c.POINTER(_P), c.c_uint32, c.c_uint32, _U)
        try:
            with Path(stderr_log).open("rb") as log:
                environment = _native_environment()
                rc, span, data = _open_log(log, lambda: opened(c.byref(lease._handle), 0, pd, arena_bytes))
                if rc or not lease._handle.value:
                    raise W8BindingError(f"W8 lease open failed: rc={rc}")
                corrected = environment == "1"
                marker = b"K2RT_W8 host_correction=avx_f16c"
                markers = [line for line in data.splitlines() if line.startswith(b"K2RT_W8 host_correction=")]
                if _native_environment() != environment or markers != ([marker] if corrected else []):
                    raise W8BindingError("W8 native open log and correction environment disagree")
            stats = lease._stats()
            lease._identity = OpenIdentity(implementation, owner, *lease._thread, pd, _pool(stats),
                                           corrected, environment, _md(data), span)
        except BaseException as exc:
            if lease._handle.value:
                try:
                    lease.close()
                except Exception as cleanup:
                    exc.add_note(str(cleanup))
                    if lease._handle.value:
                        exc.pending_lease = lease
            raise
        return lease

    def _stats(self):
        if self._thread != _pid_tid() or not self._handle.value or self._poisoned:
            raise W8BindingError("W8 lease is closed, failed or used by a foreign owner")
        stats = _Stats()
        rc = self._get_stats(self._handle, c.byref(stats))
        if (rc != 0 or stats.failed or stats.pd != self._pd or min(_pool(stats)) == 0
                or (self._identity is not None and _pool(stats) != self._identity.pool)):
            raise W8BindingError(f"invalid W8A16 session stats rc={rc} pd={stats.pd} failed={stats.failed}")
        return stats

    def upload(self, id, n, k, matrix, scales):
        if (type(id) is not int or not 0 < id < 2**31 or id in self._weights
                or type(n) is not int or type(k) is not int or not 0 < n <= 262144 or not 0 < k <= 65536
                or n % 64 or k % 64 or n * k >= 2**31
                or type(matrix) is not bytes or type(scales) is not bytes
                or len(matrix) != n * k or len(scales) != 4 * n):
            raise ValueError("invalid or existing W8 resident weight")
        before = self._stats()
        weight = UploadedWeight(id, n, k, _md(matrix), _md(scales))
        try:
            rc = self._put(self._handle, id, matrix, scales, n, k)
            after = self._stats()
            if rc or after.uploads != before.uploads + 1 or after.weight_bytes != before.weight_bytes + n*k:
                raise W8BindingError(f"W8 weight upload failed: rc={rc}")
        except BaseException:
            self._poisoned = True
            raise
        self._weights[id] = weight
        return weight

    def close(self):
        if self._thread != _pid_tid() or not self._handle.value:
            raise W8BindingError("only the live opening owner can close the W8 lease")
        self._poisoned = True
        rc = self._close(c.byref(self._handle))
        if rc or self._handle.value:
            raise W8BindingError(f"W8 close failed: rc={rc}; retained={bool(self._handle.value)}")


def _file_sha256(stream):
    digest = sha256()
    for block in iter(lambda: stream.read(1 << 20), b""):
        digest.update(block)
    return digest.hexdigest()


class W8Binding:
    """A single FC or gated operator bound to preloaded weights.

    Construct and call on the session's opening thread. The caller attests the
    provider and the session's open-time host-correction mode, holds the
    session for all calls, and retires it only after unbinding.
    """

    def __init__(self, lease, *, first, n, k, second=0):
        if type(lease) is not W8Lease or lease._identity is None:
            raise ValueError("W22 requires an owner-opened native lease")
        limit = (1 << 31) - 1
        if (type(first) is not int or type(second) is not int or not 0 < first <= limit
                or not 0 <= second <= limit or first == second):
            raise ValueError("invalid resident weight identifiers")
        gated = second != 0
        if (type(n) is not int or type(k) is not int or not 0 < n <= (65536 if gated else 262144)
                or not 0 < k <= 65536 or n % 64 or k % 64 or n * k * (2 if gated else 1) > limit):
            raise ValueError("invalid W8A16 operand dimensions")
        keys = (first, second) if gated else (first,)
        shapes = ((2*n, k), (k, n)) if gated else ((n, k),)
        weights = tuple(lease._weights.get(id) for id in keys)
        if any(weight is None or (weight.n, weight.k) != shape
               for weight, shape in zip(weights, shapes)):
            raise ValueError("W8 binding does not match the uploaded weight IDs and shapes")
        self._lease = lease
        self._descriptor = BoundWeights(lease._identity, weights)
        self._shape = n, k
        self._gated = gated
        self._attested = None
        self._poisoned = False
        library = lease._library
        self._op = (_bind(library, "gated", _P, _I, _I, _P, _P, _I, _I, _I) if gated
                    else _bind(library, "linear", _P, _I, _P, _P, _I, _I, _I))

    @property
    def n(self):
        return self._shape[0]

    @property
    def k(self):
        return self._shape[1]

    @property
    def owner(self):
        return self._descriptor.session.owner

    @property
    def pd(self):
        return self._descriptor.session.pd

    @property
    def gated(self):
        return self._gated

    @property
    def host_corr(self):
        return self._descriptor.session.host_corr and not self.gated

    def _verified(self, implementation, weights):
        descriptor = self._descriptor
        observed = tuple((weight.matrix_sha256, weight.scales_sha256) for weight in descriptor.weights)
        if (implementation != descriptor.session.implementation or weights != observed
                or self._lease._identity != descriptor.session
                or any(self._lease._weights.get(weight.id) != weight for weight in descriptor.weights)):
            raise W8BindingError("W8 provider or ordered uploaded weight identity differs from graph")
        stats = self._lease._stats()
        if stats.uploads != len(self._lease._weights):
            raise W8BindingError("W8 native upload count differs from the owner's immutable ledger")
        return stats

    def attest(self, implementation, weights):
        """Bind exact graph identities to the actual immutable uploaded weights."""
        self._attested = None
        self._verified(implementation, weights)
        self._attested = implementation, weights
        return self._descriptor

    def _input(self, value):
        if isinstance(value, FP16Host):
            m, k = value.shape
            span = value.data
        else:
            span = memoryview(value)
            if span.ndim != 2 or span.format not in ("e", "@e", "=e") or not span.c_contiguous:
                raise ValueError("W8A16 requires a 2-D contiguous native FP16 host buffer")
            m, k = span.shape
        effective_n = 2 * self.n if self.gated else self.n
        if (k != self.k or not 0 < m <= (64 if self.gated else 512)
                or m * effective_n > (1 << 31) - 1):
            raise ValueError("W8A16 input is outside the operator shape contract")
        raw = span if type(span) is bytes else span.tobytes()
        if len(raw) != 2 * m * k:
            raise ValueError("invalid FP16 buffer extent")
        return m, raw

    @staticmethod
    def _native_stats(stats):
        return NativeStats(stats.pd, stats.linear, stats.gated, stats.waits, stats.download_calls,
                           stats.owner, stats.generation, stats.stream)

    def __call__(self, value, audit, event_id):
        if not isinstance(audit, Audit22) or not _label(event_id):
            raise ValueError("W8A16 call requires an open audit and operator instance identifier")
        audit._open()
        evidence = f"k2rt_w8_stats_get_v1:{self.owner}:{event_id}"
        status = None
        before = after = None
        try:
            if self._poisoned or self._attested is None:
                raise W8BindingError("W8 binding is unverified or failed")
            m, raw = self._input(value)
            x = c.cast(c.c_char_p(raw), _P)
            width = self.k if self.gated else self.n
            storage = bytearray(2 * m * width)
            y = (c.c_uint8 * len(storage)).from_buffer(storage)
            before = self._native_stats(self._verified(*self._attested))
            session = self._lease._handle
            ids = tuple(weight.id for weight in self._descriptor.weights)
            status = (self._op(session, *ids, x, y, m, self.k, self.n) if self.gated
                      else self._op(session, *ids, x, y, m, self.n, self.k))
            observed_ns = monotonic_ns()
            after = self._native_stats(self._verified(*self._attested))
        except Exception as exc:
            self._poisoned = self._poisoned or before is not None or isinstance(exc, W8BindingError)
            observe_native_call(audit, event_id, before, after, gated=self.gated, status=status,
                                owner=self.owner, evidence_id=f"{evidence}: {exc}")
            raise
        counters = ("linear", "gated", "waits", "download_calls")
        observed = {field: (getattr(before, field), getattr(after, field)) for field in counters}
        evidence = f"{evidence}:pd={self.pd} rc={status} counters={observed}"
        observe_native_call(audit, event_id, before, after, gated=self.gated, status=status,
                            owner=self.owner, evidence_id=evidence, observed_ns=observed_ns)
        expected = replace(before, linear=before.linear + int(not self.gated),
                           gated=before.gated + int(self.gated), waits=before.waits + 1,
                           download_calls=before.download_calls + 1)
        if status != 0 or after != expected:
            self._poisoned = True
            raise W8BindingError(f"W8A16 service call failed ABI status or completion counters: rc={status}")
        if self.host_corr:
            audit.observe(ExecutionEvent(event_id + ".correction", Placement.CPU_EXPLICIT,
                                         f"{evidence}; open_log_sha256={self._descriptor.session.open_log_sha256}",
                                         owner=self.owner,
                                         observed_ns=observed_ns))
        if type(value).__module__ == "numpy":
            import numpy as np
            return np.frombuffer(storage, dtype=np.float16).reshape(m, width)
        return FP16Host(m, width, bytes(storage))
