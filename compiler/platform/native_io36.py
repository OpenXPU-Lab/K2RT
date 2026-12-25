# SPDX-License-Identifier: Apache-2.0
"""Bind the existing synchronous Native upload/download ABI to explicit graph edges."""

from hashlib import sha256
from pathlib import Path
from threading import get_ident

from compiler.portfolio import check, digest, pin
from compiler.v04.commands import View, check_view
from runtime.endpoints36 import Space
from runtime.native import Native, counter_delta
from runtime.q4_mlp35 import _Library, _verify_mapped_stack

from .mixed35 import NativeRegion
from .resident36 import EndpointSlot, Movement, TransferCompletion


def register_native_io(graph, index, recipe, source, target, *, native, name, view,
                       slot, movement, stack, capabilities, price):
    """Register one HBM boundary. The caller owns the session and its allocation lease.

    price(implementation, scope) must return the measured Cost for this exact edge.
    Every allocation held by this native session must be in the graph census.
    """
    check(isinstance(native, Native) and native.session and native.owner_thread == get_ident()
          and isinstance(view, View) and isinstance(slot, EndpointSlot)
          and type(movement) is Movement and movement in (Movement.H2D, Movement.D2H)
          and callable(price) and type(stack) is dict and stack.keys() == {"native", "owner", "xre"},
          "verified native host transfer required")
    libraries = {role: _Library(Path(path).resolve(strict=True), sha)
                 for role, (path, sha) in stack.items()}
    check(all(pin(lib.digest) for lib in libraries.values())
          and Path(native.lib._name).resolve(strict=True) == libraries["native"].path,
          "invalid native IO stack")
    initial = {role: lib.file_identity() for role, lib in libraries.items()}
    _verify_mapped_stack(native, libraries, initial)
    check_view(view, native.extents)
    allocation = slot.allocation
    check(allocation.space is Space.HBM and view.size == slot.extent
          and allocation.capacity == native.extents[view.owner, view.allocation]
          and (allocation.pd, allocation.handle, slot.offset) == native.location(view)
          and allocation.session == native.session.value, "native IO endpoint differs from physical view")
    upload = movement is Movement.H2D
    slots = ({}, {name: slot}) if upload else ({name: slot}, {})
    stack_id = {role: lib.digest for role, lib in libraries.items()}
    implementation = digest(("native.io.v1", stack_id, movement, view))
    scope = graph.endpoint_scope(index, index, recipe, source, target, implementation, slots=slots)
    original = dict(native.extents)
    buffers = dict(native.buffers)
    epoch = native.open_epoch

    def ready():
        check(native.owner_thread == get_ident() and native.session.value == allocation.session
              and native.open_epoch is epoch and native.extents == original
              and native.data_allocations == len(original) and native.buffers == buffers
              and native.location(view) == (allocation.pd, allocation.handle, slot.offset),
              "native IO identity drift")
        state = native.report()
        NativeRegion._ready(state)
        return state

    def preflight():
        ready()
        census = {(a.pd, a.handle, a.capacity) for a in graph._lease.allocations
                  if a.owner == allocation.owner and a.session == allocation.session and a.space is Space.HBM}
        for (pd, logical), size in original.items():
            _, handle, _ = native.location(View(pd, logical, 0, size))
            check((pd, handle, size) in census, "unreserved native IO allocation")
        return True

    def transfer(use, host):
        endpoint, = use.writes if upload else use.reads
        check(EndpointSlot.from_endpoint(endpoint) == slot, "unexpected IO ticket")
        before = ready()
        if upload:
            native.upload(view, host)
            payload = None
        else:
            payload = native.download(view)
        delta = counter_delta(before, ready())
        expected = "h2d_bytes" if upload else "d2h_bytes"
        check(all(value == (view.size if key == expected else 0)
                  for key, value in delta.items() if not key.endswith("_ns")),
              "native IO traffic differs from the admitted edge")
        content = sha256(host if upload else payload).hexdigest()
        return TransferCompletion(movement, digest((scope, endpoint, content, delta)), delta["h2d_bytes"],
                                  0, delta["d2h_bytes"], payload)

    def fence(_):
        ready()
        return True

    graph.register_endpoint_transfer(index, recipe, source, target, implementation, transfer,
                                     price(implementation, scope), owner=allocation.owner,
                                     capabilities=capabilities, slots=slots, movement=movement,
                                     preflight=preflight, fence=fence, binding=(native, view))
