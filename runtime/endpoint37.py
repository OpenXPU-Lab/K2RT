# SPDX-License-Identifier: Apache-2.0
"""Read back the first Q4 MLP graph's device endpoints on its owner thread."""

from hashlib import sha256
import re
from threading import get_ident

from compiler.platform.resident36 import EndpointSlot
from runtime.endpoints36 import Access, Allocation, EndpointLease, Space
from runtime.q4_mlp35 import Q4MLPSession, X_BYTES


def read_first_endpoints(session, x, graph_y, *, expected_y_sha256):
    """Return the actual resident Y as host bytes and a read-only receipt.

    Run immediately after the first successful checked request, outside its
    timing interval and before any other request can overwrite either endpoint.
    expected_y_sha256 comes from the independently accepted fixture, not graph_y.
    The caller retains the exclusive grant through worker retirement.
    """
    if (type(session) is not Q4MLPSession or not session.live
            or session._requests_completed != 1):
        raise RuntimeError("endpoint verification requires the first completed graph on its live owner")
    if (type(x) is not bytes or type(graph_y) is not bytes
            or len(x) != X_BYTES or len(graph_y) != X_BYTES
            or type(expected_y_sha256) is not str
            or re.fullmatch(r"[0-9a-f]{64}", expected_y_sha256) is None):
        raise ValueError("endpoint verification requires complete FP32 rows and an independent output pin")

    session._state = "qualifying"
    try:
        native = session._native
        before = session._ready_report()
        session._check_counts(before, {})
        epoch, native_session = native.open_epoch, native.session.value
        generation = session._grant["generation"]
        views = {name: session._program.data[name] for name in ("x", "y")}
        locations = {name: native.location(view) for name, view in views.items()}
        for name, view in views.items():
            pd, handle, offset = locations[name]
            if (pd != session.pd or handle == 0 or view.size != X_BYTES
                    or offset != view.offset or offset <= 0
                    or offset + view.size > native.extents[(pd, view.allocation)]):
                raise RuntimeError(f"invalid resident endpoint view: {name}")
        if locations["x"][1] == locations["y"][1]:
            raise RuntimeError("resident endpoints unexpectedly alias")

        lease = EndpointLease()
        slots, reads = {}, {}

        def attest(allocation):
            name = next((key for key, slot in slots.items() if slot.allocation == allocation), None)
            if name is None:
                return False
            view = views[name]
            return (native.owner_thread == get_ident() and session._state == "qualifying"
                    and native.open_epoch is epoch and native.session.value == allocation.session
                    and session._grant["generation"] == allocation.generation
                    and allocation.owner == session.owner_label and allocation.pd == session.pd
                    and native.location(view) == (allocation.pd, allocation.handle, slots[name].offset)
                    and native.extents[(view.owner, view.allocation)] == allocation.capacity)

        for name, view in views.items():
            pd, handle, offset = locations[name]
            allocation = Allocation(Space.HBM, pd, 2 * pd, session.owner_label, native_session,
                                    generation, handle, native.extents[(pd, view.allocation)], Access.READ)
            slot = slots[name] = EndpointSlot(allocation, offset, view.size, "f32", (1, X_BYTES // 4), "f32.row")
            lease.register(allocation, attest=attest)
            reads[name] = lease.endpoint(allocation, offset=slot.offset, extent=slot.extent, dtype=slot.dtype,
                                         shape=slot.shape, layout=slot.layout, access=Access.READ, initialized=True)
            slot.validate(reads[name], lease)

        def download(execution):
            if execution.reads != tuple(reads.values()) or execution.writes or execution.protect:
                raise RuntimeError("endpoint execution differs from its read-only lease")
            return {name: native.download(view) for name, view in views.items()}

        after = None

        def fence(_):
            nonlocal after
            after = session._ready_report()
            session._check_counts(after, {"d2h_bytes": 2 * X_BYTES})
            return True

        observed, _ = lease.execute(tuple(reads.values()), (), download, fence=fence)
        for slot in slots.values():
            lease.release(slot.allocation)
        if lease.held or lease.allocations:
            raise RuntimeError("read-only endpoint lease failed to retire")
        pins = {name: sha256(blob).hexdigest() for name, blob in observed.items()}
        if observed["x"] != x or observed["y"] != graph_y or pins["y"] != expected_y_sha256:
            raise RuntimeError("resident endpoint readback differs from the admitted input or graph output")
        receipt = {
            "schema": "k2rt.mlp37.endpoint-host-readback.v1",
            "owner": session.owner_label,
            "pd": session.pd,
            "generation": generation,
            "request_index": session._requests_completed,
            "graph_sha256": session.program_sha256,
            "contract": session.contract,
            "expected_y_sha256": expected_y_sha256,
            "endpoints": {
                name: {"handle": slot.allocation.handle, "offset": slot.offset, "bytes": slot.extent,
                       "capacity": slot.allocation.capacity, "dtype": slot.dtype, "shape": list(slot.shape),
                       "layout": slot.layout, "write_id": reads[name].write_id, "sha256": pins[name]}
                for name, slot in slots.items()
            },
            "lease_released": True,
            "counter_delta": {name: after[name] - before[name] for name in (
                "launch_attempts", "launches", "waits", "h2d_bytes", "d2h_bytes", "copy_bytes",
                "allocations", "releases", "bindings", "code_h2d_bytes", "code_d2h_bytes",
            )},
        }
        session._report = after
    except BaseException:
        session.close()
        raise
    session._state = "ready"
    return observed["y"], receipt
