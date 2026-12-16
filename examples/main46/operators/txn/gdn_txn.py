# SPDX-License-Identifier: Apache-2.0
"""Transactional GDN graph replay on an already admitted Native17 session."""
from dataclasses import dataclass
from struct import iter_unpack
from threading import get_ident
from typing import Callable

from compiler.v04.commands import Launch, View, Wait, check_view
from runtime.native17 import Native17

_SUCCESS = b"\x01" + bytes(63)
_OWNER = "_gdn_active_transaction"
_QUIET = ("pending_mask", "ambiguous_mask", "failed", "closing",
          "status", "sdk", "release_status", "release_sdk")
_FIXED = ("copy_bytes", "code_h2d_bytes", "code_d2h_bytes", "allocations",
          "releases", "bindings", "pd_mask", "pinned_mask")


class GDNTransactionError(RuntimeError):
    pass


@dataclass(frozen=True)
class NumericCheck:
    generation: int
    step: int
    parity: int
    layer: int
    pd: int
    history: View
    state: View
    y: View


@dataclass(frozen=True)
class ResidentIO:
    x: View
    y: View
    # The trusted owner may authenticate an already-produced device numeric
    # status for these exact views. Return the positive number of Native17 D2H
    # bytes used to check its 64-byte records, or raise. None selects full finite readback.
    verify: Callable[[NumericCheck], int] | None = None


@dataclass(frozen=True)
class LayerBinding:
    layer: int
    plan: object
    pd: int
    arenas: dict
    resident: ResidentIO | None = None


@dataclass(frozen=True)
class _Replay:
    views: dict
    commands: tuple
    status: tuple
    locations: tuple
    bindings: tuple


def _finite(raw, size):
    return (type(raw) is bytes and len(raw) == size and size % 4 == 0 and
            all((word & 0x7f800000) != 0x7f800000 for (word,) in iter_unpack("<I", raw)))


def _interval(native, view):
    pd, handle, offset = native.location(view)
    if ((pd, offset) != (view.owner, view.offset) or type(handle) is not int or handle <= 0):
        raise ValueError("invalid native view identity")
    return pd, handle, offset, offset + view.size


def _overlap(a, b):
    return a[:2] == b[:2] and a[2] < b[3] and b[2] < a[3]


class GDNExecutor:
    """Prepare both parities once, then publish only a complete token.

    current_generation() returns the admitted session generation. retire takes
    (original_generation, reason); the owner retires or quarantines that
    generation. This executor never opens, closes, binds or allocates.
    """

    def __init__(self, native: Native17, bindings, caps, *, generation,
                 current_generation, retire, first_step=0, parity=0):
        if not isinstance(native, Native17) or native.arg_slots != 17 or not native.replay or native.overlap:
            raise ValueError("admitted Native17 synchronous replay required")
        if (type(generation) is not int or generation <= 0 or type(first_step) is not int or first_step < 0
                or type(parity) is not int or parity not in (0, 1)
                or not callable(current_generation) or not callable(retire)):
            raise ValueError("invalid GDN generation or initial parity")
        self._native = native
        self._thread = get_ident()
        self._session = native.session.value if native.session else None
        self._read_generation = current_generation
        self._retire = retire
        self._generation = generation
        self._next_step = first_step
        self._parity = parity
        self._active = None
        self._failed = False
        self._caps = dict(caps)
        self._identity(generation)

        self._layers = tuple(bindings)
        if not self._layers or not all(isinstance(b, LayerBinding) for b in self._layers):
            raise ValueError("missing GDN layer bindings")
        ids = tuple(b.layer for b in self._layers)
        if any(type(i) is not int or i < 0 for i in ids) or tuple(sorted(set(ids))) != ids:
            raise ValueError("GDN layers must be unique and increasing")
        self._ids = ids
        self._plans = {}
        regions = []
        for layer in self._layers:
            self._plans[layer.layer] = self._bind_layer(layer, regions)

        if getattr(native, _OWNER, None) is not None:
            raise GDNTransactionError("shared Native17 session already has a GDN transaction")
        setattr(native, _OWNER, self)
        try:
            before = self._ready()
            for parities in self._plans.values():
                for item in parities:
                    self._identity(generation)
                    native.prevalidate(item.commands)
            self._identity(generation)
            after = self._ready()
            if any(after[k] != before[k] for k in (*_FIXED, "launch_attempts", "launches", "waits",
                                                   "h2d_bytes", "d2h_bytes")):
                raise GDNTransactionError("Native17 preparation performed unexpected work")
        except BaseException as exc:
            self._invalidate(exc)
            raise
        finally:
            if getattr(native, _OWNER, None) is self:
                delattr(native, _OWNER)

    @property
    def parity(self):
        """Parity of the last committed states, even after a retirement."""
        return self._parity

    @property
    def next_step(self):
        return self._next_step

    @property
    def retired(self):
        return self._failed

    def _identity(self, generation):
        if (self._failed or type(generation) is not int or generation != self._generation
                or self._thread != get_ident() or self._native.owner_thread != self._thread
                or not self._session or not self._native.session or self._native.session.value != self._session):
            raise GDNTransactionError("wrong or retired session, generation or owner thread")
        actual = self._read_generation()
        if type(actual) is not int or actual != generation:
            raise GDNTransactionError("owner generation drift")

    def _invalidate(self, reason):
        if not self._failed:
            self._failed = True
            self._retire(self._generation, reason)

    def _ready(self, pd=None):
        r = self._native.report()
        if any(r[k] != 0 for k in _QUIET):
            raise GDNTransactionError("Native17 session is not idle and healthy")
        if pd is not None and not (r["pd_mask"] & r["pinned_mask"] & (1 << pd)):
            raise GDNTransactionError("physical domain is not pinned in the owner")
        return r

    def _validate_view(self, view, pd):
        if (not isinstance(view, View) or type(view.owner) is not int or view.owner != pd
                or type(view.allocation) is not int or view.allocation <= 0):
            raise ValueError("foreign or invalid GDN view")
        key = (view.owner, view.allocation)
        if (type(self._caps.get(key)) is not int or self._caps[key] <= 0 or
                self._caps[key] > self._native.extents.get(key, 0)):
            raise ValueError("unregistered or oversized GDN allocation")
        check_view(view, self._caps, alignment=256)
        return _interval(self._native, view)

    def _bind_layer(self, layer, regions):
        if (type(layer.pd) is not int or layer.pd not in (0, 1)
                or set(layer.arenas) != {"weights", "state", "scratch"}):
            raise ValueError("GDN domain or arena inventory")
        arenas = dict(layer.arenas)
        memory = [(kind, self._validate_view(view, layer.pd)) for kind, view in arenas.items()]
        for i, (_, span) in enumerate(memory):
            if any(_overlap(span, right) for _, right in memory[i + 1:]):
                raise ValueError("overlapping arenas inside a GDN layer")
        if layer.resident is not None:
            if (not isinstance(layer.resident, ResidentIO) or
                    (layer.resident.verify is not None and not callable(layer.resident.verify))):
                raise ValueError("invalid resident boundary")
            for view in (layer.resident.x, layer.resident.y):
                span = self._validate_view(view, layer.pd)
                if any(kind != "scratch" and _overlap(span, right) for kind, right in memory):
                    raise ValueError("resident endpoint aliases persistent state or weights")
                memory.append(("scratch", span))
        for kind, span in memory:
            for other, right in regions:
                if (kind, other) not in (("weights", "weights"), ("scratch", "scratch")) and _overlap(span, right):
                    raise ValueError("persistent GDN state overlaps another layer's storage")
        regions.extend(memory)
        parities = []
        for parity in (0, 1):
            views = dict(layer.plan.views(arenas, parity))
            if layer.resident is not None:
                views.update(x=layer.resident.x, y=layer.resident.y)
            span = tuple((name, self._validate_view(view, layer.pd)) for name, view in views.items())
            for i, (_, left) in enumerate(span):
                if any(_overlap(left, right) for _, right in span[i + 1:]):
                    raise ValueError("aliased GDN physical views")
            ops = layer.plan.commands(views, self._caps, layer.pd)
            if (type(ops) is not tuple or len(ops) < 2 or type(ops[-1]) is not Wait
                    or ops[-1].owner != layer.pd
                    or any(type(op) is not Launch or op.owner != layer.pd for op in ops[:-1])):
                raise ValueError("GDN requires same-PD launches and one final wait")
            status = tuple(layer.plan.status_roles())
            if (not status or len(set(status)) != len(status)
                    or any(name not in views or views[name].size % len(_SUCCESS) for name in status)):
                raise ValueError("invalid GDN status records")
            kernel_keys = tuple(dict.fromkeys((op.owner, op.kernel.symbol) for op in ops[:-1]))
            records = tuple((key, self._native.kernels[key]) for key in kernel_keys)
            parities.append(_Replay(views, ops, status, span, records))
        zero, one = (item.views for item in parities)
        for current, following in (("history", "next_history"), ("state", "next_state")):
            if zero[current] != one[following] or zero[following] != one[current]:
                raise ValueError("GDN parity does not exchange distinct state spans")
        if any(zero[name] != one[name] for name in zero if name not in
               ("history", "next_history", "state", "next_state")):
            raise ValueError("unexpected non-state GDN parity change")
        return tuple(parities)

    def state_views(self, layer):
        current = self._plans[layer][self._parity].views
        return current["history"], current["state"]

    def begin(self, generation, step):
        if (self._thread != get_ident() or self._active is not None
                or getattr(self._native, _OWNER, None) is not None
                or type(step) is not int or step != self._next_step):
            raise GDNTransactionError("GDN transaction reentry, wrong thread or wrong token step")
        active = _Token(self, generation)
        self._active = active
        setattr(self._native, _OWNER, active)
        try:
            self._identity(generation)
        except BaseException:
            active._release()
            raise
        try:
            self._ready()
        except BaseException as exc:
            active._abort(exc)
            raise
        return active

    def _run_layer(self, layer, host_x, generation):
        self._identity(generation)
        record = self._plans[layer.layer][self._parity]
        views = record.views
        native = self._native
        if (tuple((key, _interval(native, view)) for key, view in views.items()) != record.locations
                or tuple((key, native.kernels[key]) for key, _ in record.bindings) != record.bindings):
            raise GDNTransactionError("GDN view or image was rebound after preparation")
        if layer.resident is None:
            if not _finite(host_x, views["x"].size):
                raise GDNTransactionError("invalid FP32 Host boundary input")
        elif host_x is not None:
            raise GDNTransactionError("resident GDN input forbids Host upload")

        before = self._ready(layer.pd)
        uploads = 0
        if host_x is not None:
            native.upload(views["x"], host_x)
            uploads += views["x"].size
        for role in record.status:
            view = views[role]
            native.upload(view, bytes(view.size))
            uploads += view.size
        self._identity(generation)
        native.execute(record.commands)
        self._identity(generation)
        self._ready(layer.pd)

        downloads = 0
        for role in record.status:
            view = views[role]
            data = native.download(view)
            downloads += view.size
            if data != _SUCCESS * (view.size // len(_SUCCESS)):
                raise GDNTransactionError(f"GDN status failed: layer {layer.layer}, {role}")
        verify = layer.resident.verify if layer.resident is not None else None
        if verify is not None:
            checked = verify(NumericCheck(generation, self._next_step, self._parity, layer.layer, layer.pd,
                                          views["next_history"], views["next_state"], views["y"]))
            if type(checked) is not int or checked <= 0 or checked % len(_SUCCESS):
                raise GDNTransactionError("invalid device numeric status attestation")
            downloads += checked
            data = None
        else:
            for role in ("next_history", "next_state", "y"):
                view = views[role]
                data = native.download(view)
                downloads += view.size
                if not _finite(data, view.size):
                    raise GDNTransactionError(f"nonfinite or incomplete GDN output: layer {layer.layer}, {role}")
        self._identity(generation)
        after = self._ready(layer.pd)
        if (any(after[k] != before[k] for k in _FIXED)
                or any(after[k] - before[k] != len(record.commands) - 1 for k in ("launches", "launch_attempts"))
                or after["waits"] - before["waits"] != 1
                or after["h2d_bytes"] - before["h2d_bytes"] != uploads
                or after["d2h_bytes"] - before["d2h_bytes"] != downloads):
            raise GDNTransactionError("GDN replay counter mismatch")
        return data if layer.resident is None else views["y"]


class _Token:
    def __init__(self, executor, generation):
        self._gdn = executor
        self._generation = generation
        self._position = 0
        self._busy = False
        self._finished = False

    def _release(self):
        self._gdn._active = None
        if getattr(self._gdn._native, _OWNER, None) is self:
            delattr(self._gdn._native, _OWNER)
        self._finished = True

    def _abort(self, error):
        try:
            self._gdn._invalidate(error)
        finally:
            self._release()

    def _assert_active(self):
        if (self._finished or self._busy or self._gdn._active is not self
                or self._gdn._thread != get_ident()
                or getattr(self._gdn._native, _OWNER, None) is not self):
            raise GDNTransactionError("stale, foreign-thread or reentrant GDN transaction")

    def run(self, layer, *, host_x=None):
        """Run the next GDN layer and return its provisional result."""
        self._assert_active()
        self._busy = True
        try:
            gdn = self._gdn
            if self._position >= len(gdn._ids) or type(layer) is not int or layer != gdn._ids[self._position]:
                raise GDNTransactionError("GDN layer order or duplicate replay")
            value = gdn._run_layer(gdn._layers[self._position], host_x, self._generation)
            self._position += 1
            return value
        except BaseException as exc:
            self._abort(exc)
            raise
        finally:
            self._busy = False

    def commit(self):
        self._assert_active()
        self._busy = True
        try:
            gdn = self._gdn
            gdn._identity(self._generation)
            if self._position != len(gdn._ids):
                raise GDNTransactionError("cannot publish incomplete GDN token")
            gdn._ready()
            gdn._parity ^= 1
            gdn._next_step += 1
            self._release()
        except BaseException as exc:
            self._abort(exc)
            raise
        finally:
            self._busy = False

    def __enter__(self):
        self._assert_active()
        return self

    def __exit__(self, typ, value, tb):
        if not self._finished:
            self._assert_active()
            if value is not None:
                self._abort(value)
            else:
                error = GDNTransactionError("GDN transaction was not committed")
                self._abort(error)
                raise error
        return False
