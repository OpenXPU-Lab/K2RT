"""Prove actual Bonsai segment apertures and sampled paged I/O with zero kernel dispatches."""

from argparse import ArgumentParser
import ctypes as c
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import time

from compiler.placement.paged_deploy import bind_segments
from compiler.v04.commands import View

from .harness import GUARD, Ledger, checked, file_hash, parse_grants, require
from .native import Grant, Handle, I32, NativeError, Report, U32, U64


PLACEMENT_SHA = "2ca3652809a35cc76fec7a811682529fb02d091f49f31dc0171b3f2e366702b5"
BLOCKED = 3
APERTURE = 1 << 32
GUARD_BYTES = len(GUARD)


class ApertureBlocked(RuntimeError):
    def __init__(self, owner, slot):
        super().__init__(f"PD{owner} segment {slot} cannot fit one physical 4 GiB aperture")
        self.owner, self.slot = owner, slot


class Probe:
    def __init__(self, library):
        lib = self.lib = c.CDLL(str(library.resolve()))
        ptr = c.POINTER
        functions = dict(open=(ptr(Grant), c.c_size_t, ptr(Handle)),
                         alloc=(Handle, U32, U64, ptr(U64)), release=(Handle, U32, ptr(U64)),
                         upload=(Handle, U32, U64, U64, Handle, U64), download=(Handle, U32, U64, U64, Handle, U64),
                         probe_aperture=(Handle, U32, U64, U64, ptr(U64)),
                         report_state=(Handle, ptr(Report)), close=(ptr(Handle),))
        self.functions = {}
        for name, signature in functions.items():
            fn = getattr(lib, "k2rt_v04_" + name)
            fn.argtypes = signature
            fn.restype = I32
            self.functions[name] = fn
        for name in ("bind", "validate_launch", "launch"):
            require(not hasattr(lib, "k2rt_v04_" + name), "probe library must export no code-binding or launch entry")
        self.session = Handle()
        self.buffers = {}

    def call(self, name, *args):
        code = self.functions[name](*args)
        if code:
            raise NativeError(name, code)

    def open(self, grants):
        args = (Grant * len(grants))(*(Grant(**item) for item in grants))
        self.call("open", args, len(args), c.byref(self.session))

    def allocate(self, pd, slot, size):
        identifier = U64()
        self.call("alloc", self.session, pd, size, c.byref(identifier))
        self.buffers[pd, slot] = identifier

    def verify_aperture(self, pd, slot, size):
        base = U64()
        status = self.functions["probe_aperture"](self.session, pd, self.buffers[pd, slot], size, c.byref(base))
        if status == -9:
            raise ApertureBlocked(pd, slot)
        if status:
            raise NativeError("probe_aperture", status)
        return base.value

    def transfer(self, view, data=None):
        address = (self.session, view.owner, self.buffers[view.owner, view.allocation], view.offset)
        if data is not None:
            require(len(data) == view.size, "probe upload size differs from its view")
            self.call("upload", *address, c.c_char_p(data), view.size)
            return None
        target = (c.c_uint8 * view.size)()
        self.call("download", *address, target, view.size)
        return bytes(target)

    def report(self):
        result = Report()
        self.call("report_state", self.session, c.byref(result))
        return {name: getattr(result, name) for name, _ in Report._fields_}

    def release_known(self):
        for (pd, slot), identifier in reversed(self.buffers.items()):
            self.call("release", self.session, pd, c.byref(identifier))
            require(identifier.value == 0, f"PD{pd} segment {slot} release did not consume the handle")

    def close(self):
        return self.functions["close"](c.byref(self.session))


def prepare(placement, memory, memory_sha):
    layout = json.loads(checked(placement / "placement.json", PLACEMENT_SHA))
    audit = json.loads(checked(memory, memory_sha))
    verified = next(row for row in audit["scenarios"] if row["positions"] == [200004])
    require(verified["fits_offline"] and verified["archive_sha256"] == PLACEMENT_SHA and layout["positions"] == [200004]
            and layout["physical_allocations"] == 0 and len(layout["pages"]) == 16
            and tuple(map(len, layout["segment_bytes"])) == (4, 4), "unexpected placement audit")
    actual_sizes, sample = {}, []
    for pd, segments in enumerate(layout["segment_bytes"]):
        page = audit["actual"][pd]["page_bytes"]
        available = audit["actual"][pd]["available_bytes"]
        require(page == 131072 and layout["reserve"][pd] == 512 << 20, "unadmitted device page or reserve values")
        rounded = 0
        for index, size in enumerate(segments):
            allocated = size + 2 * GUARD_BYTES
            require(0 < allocated <= 1 << 31 and not size % 64, "segment exceeds conservative scope")
            actual_sizes[pd, index] = allocated
            rounded += (allocated + page - 1) // page * page
            sample.extend((View(pd, index, 0, GUARD_BYTES), View(pd, index, allocated - GUARD_BYTES, GUARD_BYTES)))
        require(0 < rounded <= available - layout["reserve"][pd], "rounded physical allocation exceeds measured budget")
        verified["owners"][pd]["probe_page_charge_bytes"] = rounded

    writes = [(view, GUARD) for view in sample]
    for page in layout["pages"]:
        owner, slot = page["pd"], page["segment"]
        table = checked(placement / (page["name"] + ".u32le"), page["table_sha256"])
        slots = page["logical_pages"]
        page_map = struct.unpack_from(f"<{slots}I", table)
        require(sorted(page_map) == list(range(slots)) and not any(table[slots * 4:]), "invalid local page permutation")
        start = GUARD_BYTES + page["data_offset"]
        end = start + page["page_bytes"] * slots
        table_start = GUARD_BYTES + page["table_offset"]
        writes.extend(((View(owner, slot, table_start - GUARD_BYTES, GUARD_BYTES), GUARD),
                       (View(owner, slot, table_start, len(table)), table), (View(owner, slot, end, GUARD_BYTES), GUARD)))
        for logical, row in ((0, 0), (slots - 1, page["last_page_live"] - 1)):
            for group in range(4):
                begin = start + ((page_map[logical] * 4 + group) * 256 + row) * 576
                for offset in (begin, begin + 576 - GUARD_BYTES):
                    payload = sha256(f"{page['name']}/{logical}/{row}/{group}/{offset}".encode()).digest() * 2
                    writes.append((View(owner, slot, offset, len(payload)), payload))
    ordered = sorted(writes, key=lambda item: (item[0].owner, item[0].allocation, item[0].offset))
    for view, _ in ordered:
        require(view.offset % 64 == 0 and view.offset + view.size <= actual_sizes[view.owner, view.allocation],
                "probe write exceeds its owned device segment")
    for (left, _), (right, _) in zip(ordered, ordered[1:]):
        if (left.owner, left.allocation) == (right.owner, right.allocation):
            require(left.offset + left.size <= right.offset, "overlapping probe samples")
    total = sum(view.size for view, _ in writes)
    require(total <= 1 << 20, "placement probe host sample budget exceeded")
    metadata = dict(placement_sha256=PLACEMENT_SHA, capacity_receipt_sha256=memory_sha, positions=layout["positions"],
                    sampled_device_boot_id=audit["boot_id"], owners=verified["owners"], writes=len(writes),
                    logical_payload_bytes=total, compiled_probe_no_launch_exports=True)
    return layout, actual_sizes, writes, metadata


def operate(args):
    layout, sizes, writes, metadata = prepare(args.placement, args.capacity, args.capacity_sha256)
    if args.preflight:
        print(json.dumps(metadata, indent=2))
        return 0
    require(args.native and args.native_sha256 and args.grant and args.out, "admitted probe provider and grants are required")
    with args.native.open("rb") as library:
        require(file_hash(library) == args.native_sha256, "isolated probe provider hash differs")
    grants, digest = parse_grants(args.grant, {0, 1})
    log = Ledger(args.out)
    log.add("prepared", **metadata, provider_sha256=args.native_sha256, grant_sha256=digest, grants=grants)
    probe = Probe(args.native)
    bases = [[], []]
    salt = os.urandom(32)
    blocked = None
    try:
        probe.open(grants)
        for (pd, slot), size in sorted(sizes.items()):
            log.add("allocation_begin", pd=pd, segment=slot, bytes=size)
            probe.allocate(pd, slot, size)
            try:
                base = probe.verify_aperture(pd, slot, size)
            except ApertureBlocked as error:
                blocked = error
                break
            bases[pd].append(base + GUARD_BYTES)
            fingerprint = sha256(salt + struct.pack("<IIQ", pd, slot, base)).hexdigest()
            log.add("aperture", pd=pd, segment=slot, bytes=size, address_hash=fingerprint,
                    aligned_64=True, single_aperture_bytes=APERTURE)
        if blocked is None:
            resolved = bind_segments(layout, bases)
            log.add("placement_bound", regions=len(resolved), segments=len(sizes), sampled_views=len(writes))
            for view, data in writes:
                probe.transfer(view, data)
            for view, data in writes:
                require(probe.transfer(view) == data, f"device differed on PD{view.owner} local view at {view.offset}")
            # This probe measures placement, not latency. Keep the allocations
            # live across multiple samples by the independent 40 ms monitor.
            log.add("resident_sample_begin", guard_and_payload_verified=True)
            time.sleep(0.30)
            log.add("resident_sample_end")
        else:
            log.add("aperture_blocked", pd=blocked.owner, segment=blocked.slot, data_writes=0)
        state = probe.report()
        expected_bytes = 0 if blocked else metadata["logical_payload_bytes"]
        require(state["h2d_bytes"] == state["d2h_bytes"] == expected_bytes and
                all(state[key] == 0 for key in ("launches", "launch_attempts", "waits", "bindings", "code_h2d_bytes", "code_d2h_bytes")),
                "probe exercised an unexpected path or did not cover all samples")
        probe.release_known()
        released = probe.report()
        require(released["allocations"] == released["releases"] == len(probe.buffers) and
                not (released["pending_mask"] or released["pinned_mask"] or released["failed"]),
                "not all Rust-owned allocations were explicitly released")
        log.add("released", provider=released)
        require(probe.close() == 0 and not probe.session, "unbound probe stream could not be retired")
        log.add("placement_probe_terminal", status="blocked_aperture" if blocked else "passed", provider=released,
                clean_close=True, data_writes=0 if blocked else len(writes))
        return BLOCKED if blocked else 0
    except BaseException as error:
        log.add("placement_probe_error", error=type(error).__name__, message=str(error),
                provider=probe.report() if probe.session else None)
        raise
    finally:
        if probe.session:
            status = probe.close()
            log.add("cleanup", native_status=status, retained=bool(probe.session))
        log.file.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--placement", type=Path, required=True)
    parser.add_argument("--capacity", type=Path, required=True)
    parser.add_argument("--capacity-sha256", required=True)
    parser.add_argument("--native", type=Path)
    parser.add_argument("--native-sha256")
    parser.add_argument("--grant", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--preflight", action="store_true")
    raise SystemExit(operate(parser.parse_args()))
