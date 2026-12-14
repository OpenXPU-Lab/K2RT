# SPDX-License-Identifier: Apache-2.0
"""Opt-in same-owner ROWS precision region after the original Main37 endpoint gate."""

from hashlib import sha256
import json
from pathlib import Path
from threading import get_ident
from time import perf_counter_ns

from compiler.platform.resident36 import EndpointSlot
from compiler.v04.commands import Launch, View, Wait, check_launch
from compiler.v04.program import ROWS
from runtime import q4_mlp35 as q4
from runtime.endpoints36 import Access, Allocation, EndpointLease, Space
from tensor.kl1_rows12.contract import physical, validate_addresses


MATERIALS = "8d5887e89023e7993cdaad5f4d7ffb33c7e1794b49ed23b10f89b8c444b83df4"
SCALARS = (28, 128, 32, 1)
SPANS = (14336, 14336, 14336, 3712, 448)
IMAGE_BYTES, CODE_EXTENT = 5860, 5888
STATES = ("pending_mask", "ambiguous_mask", "failed", "closing", "status", "sdk", "release_status")
COUNTERS = ("launch_attempts", "launches", "waits", "h2d_bytes", "d2h_bytes", "copy_bytes",
            "allocations", "releases", "bindings", "code_h2d_bytes", "code_d2h_bytes")
ROLES = ("source", "residual", "output", "codes", "status")
NAMES = dict(zip(ROLES[1:], ("residual.bin", "mixed-y.bin", "codes.bin", "status.bin"), strict=True))


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(payload):
    return sha256(payload).hexdigest()


def save(path, payload):
    with path.open("xb") as stream:
        check(stream.write(payload) == len(payload), f"short evidence write: {path.name}")


def encoded(value):
    return (json.dumps(value, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def read(path, limit):
    check(path.is_absolute() and path.resolve(strict=True) == path and path.is_file(), "noncanonical mix asset")
    with path.open("rb") as stream:
        payload = stream.read(limit + 1)
    check(0 < len(payload) <= limit, f"invalid bounded asset: {path.name}")
    return payload


def load_assets(assets):
    manifest_raw = read(assets / "manifest.json", 32000)
    check(digest(manifest_raw) == MATERIALS, "mixed materials manifest identity changed")
    manifest = json.loads(manifest_raw)
    check(manifest["shape"] == list(SCALARS) and manifest["spans"] == list(SPANS)
          and manifest["image"]["registration_bytes"] == CODE_EXTENT and manifest["image"]["symbol"] == ROWS.symbol,
          "mixed geometry or admitted image changed")
    payloads = {}
    for name, info in manifest["files"].items():
        body = read(assets / name, info["bytes"])
        check(len(body) == info["bytes"] and digest(body) == info["sha256"], f"mixed asset identity: {name}")
        payloads[name] = body
    check(len(payloads["rows.bin"]) == IMAGE_BYTES and payloads["rows.elf"].startswith(b"\x7fELF")
          and digest(payloads["rows.bin"]) == manifest["image"]["image_sha256"], "ROWS image identity")
    return manifest, payloads


def measured_delta(session, before, *, allocations=0, bindings=0, code=0, h2d=0, d2h=0, dispatches=0):
    after = session._ready_report()
    check(all(after[key] == 0 for key in STATES), "mixed session not ready")
    observed = {key: after[key] - before[key] for key in COUNTERS}
    expected = dict.fromkeys(COUNTERS, 0) | dict(allocations=allocations, bindings=bindings,
                                               code_h2d_bytes=code, code_d2h_bytes=code,
                                               h2d_bytes=h2d, d2h_bytes=d2h,
                                               launch_attempts=dispatches, launches=dispatches, waits=dispatches)
    check(observed == expected, f"mixed native counter delta: {observed}")
    session._report = after
    return observed


def prepare_views(session):
    native = session._native
    old = session._program.allocations
    windows = {"source": old["y"]}
    first_free = max(native_view.allocation for native_view in old.values()) + 1
    for i, (name, size) in enumerate(zip(ROLES[1:], SPANS[1:], strict=True)):
        windows[name] = View(session.pd, first_free + i, 0, size + 2 * len(q4.GUARD))
    check(all((view.owner, view.allocation) not in native.extents for name, view in windows.items()
              if name != "source"), "mixed scratch shadows an existing allocation")
    return windows, {name: View(window.owner, window.allocation, len(q4.GUARD), window.size - 2 * len(q4.GUARD))
                     for name, window in windows.items()}


def run_residual(session, endpoint, *, assets, out, authorize):
    """Use the first precision request's resident Y without another upload or owner.

    The enclosing controller needs a new grant that explicitly includes the
    extra ROWS dispatch. The caller always retains responsibility for closing,
    recording both physical queues, and retiring the worker/process.
    """
    check(type(session) is q4.Q4MLPSession and session.live and session.gate_encoder == "community"
          and session._requests_completed == 1 and callable(authorize), "residual requires the first checked Q4 graph")
    manifest, payloads = load_assets(assets)
    native = session._native
    generation = session._grant["generation"]
    y = session._program.data["y"]
    source_pin = manifest["source_y_sha256"]
    original = endpoint["endpoints"]["y"]
    check(endpoint["schema"] == "k2rt.mlp37.endpoint-host-readback.v1" and endpoint["lease_released"] is True
          and (endpoint["owner"], endpoint["pd"], endpoint["generation"], endpoint["graph_sha256"])
          == (session.owner_label, session.pd, generation, session.program_sha256)
          and original["sha256"] == endpoint["expected_y_sha256"] == source_pin
          and (session.pd, original["handle"], original["offset"]) == native.location(y)
          and original["bytes"] == y.size, "residual was not given the first graph's live checked Y")
    check(out.is_absolute() and out.parent.resolve(strict=True) == out.parent, "noncanonical residual evidence root")
    out.mkdir(mode=0o700)
    report = {"schema": "k2rt.mlp37.residual-region.v1", "passed": False, "materials_sha256": MATERIALS,
              "owner": session.owner_label, "pd": session.pd, "generation": generation,
              "source_graph_sha256": session.program_sha256, "source_endpoint": original,
              "image_sha256": digest(payloads["rows.bin"]), "elf_sha256": digest(payloads["rows.elf"]),
              "shape": list(SCALARS), "spans": list(SPANS), "hardware_ns": None, "price_eligible": False}
    try:
        authorize()
        starting = report["native_before_setup"] = session._ready_report()
        measured_delta(session, session._report)
        windows, views = prepare_views(session)
        check((session.pd, ROWS.symbol) not in native.kernels, "ROWS image unexpectedly prebound")
        for name, view in windows.items():
            if name != "source":
                native.allocate(session.pd, view.allocation, view.size)
        native.bind(session.pd, ROWS, {"pc": 0, "sha256": report["image_sha256"]}, payloads["rows.bin"])
        bound = native.kernels[session.pd, ROWS.symbol]
        check(bound.handle > 0 and (bound.engine, bound.pc, bound.digest, bound.abi)
              == ("cl", 0, report["image_sha256"], (4, 16, ROWS.kinds)), "ROWS bindings changed")
        report["image_handle"] = bound.handle
        q4._check_apertures(native, session._program.allocations | {key: value for key, value in windows.items()
                                                                   if key != "source"})
        addresses = {name: native.aperture(window) for name, window in windows.items()}
        validate_addresses(physical(SCALARS), tuple(addresses[name] + views[name].offset for name in ROLES))
        commands = (Launch(session.pd, ROWS, (*views.values(), *SCALARS)), Wait(session.pd))
        check_launch(commands[0], ROWS, native.extents)
        native.prevalidate(commands)
        guards = {"source": q4.GUARD} | {name: bytes([0xA6 + i]) * len(q4.GUARD)
                                        for i, name in enumerate(ROLES[1:])}
        bodies = {"residual": payloads["residual.bin"]} | {name: bytes([0xF9 + i]) * views[name].size
                                                          for i, name in enumerate(ROLES[2:])}
        for name, body in bodies.items():
            native.upload(windows[name], guards[name] + body + guards[name])
        report["setup_delta"] = measured_delta(session, starting, allocations=5, bindings=1, code=CODE_EXTENT,
                                               h2d=sum(windows[name].size for name in ROLES[1:]))
        report["bindings"] = {name: {"handle": native.location(view)[1], "offset": view.offset,
                                     "base": addresses[name], "bytes": view.size, "capacity": windows[name].size,
                                     "guard_sha256": digest(guards[name])} for name, view in views.items()}

        def capture(phase):
            before = session._ready_report()
            notes = {}
            for name, window in windows.items():
                raw = native.download(window)
                save(out / f"{phase}-{name}.bin", raw)
                guard = guards[name]
                body = raw[len(guard):-len(guard)]
                check(len(raw) == window.size and raw[:len(guard)] == raw[-len(guard):] == guard,
                      f"mixed guard changed: {phase}/{name}")
                if name == "source":
                    check(digest(body) == source_pin, "ROWS read from or overwrote a different Q4 Y")
                else:
                    expected = bodies[name] if phase == "pre" else payloads[NAMES[name]]
                    check(body == expected, f"mixed numeric mismatch: {phase}/{name}")
                notes[name] = {"sha256": digest(raw), "body_sha256": digest(body)}
            report[phase] = notes
            report[f"{phase}_delta"] = measured_delta(session, before, d2h=sum(v.size for v in windows.values()))

        capture("pre")
        authorize()
        lease = EndpointLease()
        slots, tickets = {}, {}
        epoch, handle = native.open_epoch, native.session.value
        for role, dtype, shape in zip(ROLES, ("f32", "f32", "f32", "u8", "u32"),
                                      ((1, q4.H), (1, q4.H), (1, q4.H), (3712,), (112,)), strict=True):
            view = views[role]
            access = Access.READ if role in ROLES[:2] else Access.READ_WRITE
            allocation = Allocation(Space.HBM, session.pd, 2 * session.pd, session.owner_label, handle, generation,
                                    native.location(view)[1], windows[role].size, access)
            slot = slots[role] = EndpointSlot(allocation, view.offset, view.size, dtype, shape, "rows37")

            def attest(item, record=allocation, bound_view=view):
                return (session.live and native.owner_thread == get_ident() and native.open_epoch is epoch
                        and session._grant["generation"] == generation and native.session.value == handle
                        and item == record and native.location(bound_view) == (item.pd, item.handle, bound_view.offset)
                        and native.extents[(bound_view.owner, bound_view.allocation)] == item.capacity)

            lease.register(allocation, attest=attest)
            tickets[role] = (lease.endpoint(allocation, offset=slot.offset, extent=slot.extent, dtype=slot.dtype,
                                            shape=slot.shape, layout=slot.layout, access=Access.READ, initialized=True)
                             if access is Access.READ else slot.ticket(lease))
        reads = tuple(tickets[name] for name in ROLES[:2])
        writes = tuple(tickets[name] for name in ROLES[2:])
        before = report["native_before_graph"] = session._ready_report()

        def execute(use):
            check(use.reads == reads and use.writes == writes and not use.protect, "ROWS lease execution changed")
            calls = native.execution_calls
            start = perf_counter_ns()
            native.execute(commands)
            report["graph_ns"] = perf_counter_ns() - start
            check(native.execution_calls == calls + 1, "expected one native residual graph")

        def fence(_):
            report["graph_delta"] = measured_delta(session, before, dispatches=1)
            return True

        _, committed = lease.execute(reads, writes, execute, fence=fence)
        check(committed == writes, "ROWS did not publish its successful write generations")
        for name in ROLES[2:]:
            slots[name].validate(tickets[name], lease)
        for slot in slots.values():
            lease.release(slot.allocation)
        check(not lease.held and not lease.allocations, "ROWS endpoint lease was not retired")
        report["lease_released"] = True
        report["write_ids"] = {name: tickets[name].write_id for name in ROLES}
        capture("post")
        authorize()
        report["passed"] = True
        save(out / "report.json", encoded(report))
        return report
    except BaseException as error:
        report["failure"] = f"{type(error).__name__}: {error}"
        save(out / "failure.json", encoded(report))
        raise
