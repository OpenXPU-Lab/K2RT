"""Reopen the admitted SIMD v2 decode fixture repeatedly on one XRE thread."""

import argparse
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from runtime.native import Arg, Grant, Handle as H, I32, Image, Report, U8, U32, U64


P = c.POINTER
DECODE_SHA = "31409107de824343ad80e2fd437d5e92afc4cf05edbad633ba62fbdefd71af03"
SYMBOL = b"k2rt_v04_q8_simd_v2_decode"
ROWS, COLUMNS, GUARD = 32, 128, 64


def report_fields(report):
    return {key: getattr(report, key) for key, _ in report._fields_}


def check(rc, operation):
    if rc:
        raise RuntimeError(f"{operation} returned {rc}")


def emit(event, **fields):
    print(json.dumps({"event": event, "pid": os.getpid(), **fields}), flush=True)


def rss_kib():
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    raise RuntimeError("process RSS unavailable")


def load_library(path):
    native = c.CDLL(str(path.resolve()))
    signatures = {
        "open": (P(Grant), c.c_size_t, P(H)),
        "bind": (H, U32, P(Image), H, c.c_size_t, P(U64)),
        "alloc": (H, U32, U64, P(U64)),
        "upload": (H, U32, U64, U64, H, U64),
        "download": (H, U32, U64, U64, H, U64),
        "validate_launch": (H, U32, U64, P(Arg), c.c_size_t),
        "launch": (H, U32, U64, P(Arg), c.c_size_t),
        "wait": (H, U32),
        "report_state": (H, P(Report)),
        "close": (P(H),),
    }
    api = {name: getattr(native, "k2rt_v04_" + name) for name in signatures}
    for name, operation in api.items():
        operation.argtypes, operation.restype = signatures[name], I32
    return api


def run_cycle(api, grant, payload, image, cycle, previous_kernel, previous_buffer):
    begin_ns, before_rss = time.monotonic_ns(), rss_kib()
    session, kernel, report = H(), U64(), Report()
    pd = grant.pd
    try:
        check(api["open"](c.byref(grant), 1, c.byref(session)), "open")
        check(api["bind"](session, pd, c.byref(image), payload, len(payload), c.byref(kernel)), "bind")
        if not kernel.value or kernel.value == previous_kernel:
            raise RuntimeError("reused session-local kernel handle")
        weight_row = [(index + cycle) % 19 - 9 for index in range(ROWS)]
        weights = b"".join((b"\0\x3c" + bytes([q & 255]) * 32) * 4 for q in weight_row)
        act_value = (cycle % 11 + 1) / 8
        acts = struct.pack(f"<{COLUMNS}f", *([act_value] * COLUMNS))
        canary = b"\xa7" * GUARD
        output_bytes = ROWS * 4
        initial_out = canary + b"\xd9" * output_bytes + canary
        ids = []
        for data in (weights, acts, initial_out):
            handle = U64()
            check(api["alloc"](session, pd, len(data), c.byref(handle)), "allocate")
            check(api["upload"](session, pd, handle.value, 0, data, len(data)), "upload")
            ids.append(handle.value)
        args = (Arg * 7)(Arg(ids[0], 0, len(weights), 1, 0), Arg(ids[1], 0, len(acts), 1, 0),
                         Arg(ids[2], GUARD, output_bytes, 1, 0), Arg(ROWS, 0, 0, 2, 0),
                         Arg(COLUMNS, 0, 0, 2, 0), Arg(1, 0, 0, 2, 0), Arg(ROWS, 0, 0, 2, 0))
        if previous_kernel and api["validate_launch"](session, pd, previous_kernel, args, len(args)) != -1:
            raise RuntimeError("previous session kernel still accepted")
        if previous_buffer:
            if previous_buffer in ids:
                raise RuntimeError("reused session-local data buffer handle")
            args[0].value = previous_buffer
            if api["validate_launch"](session, pd, kernel.value, args, len(args)) != -1:
                raise RuntimeError("previous session data buffer still accepted")
            args[0].value = ids[0]
        check(api["launch"](session, pd, kernel.value, args, len(args)), "launch")
        check(api["wait"](session, pd), "wait")
        output = c.create_string_buffer(len(initial_out))
        check(api["download"](session, pd, ids[2], 0, output, len(initial_out)), "download")
        expected = struct.pack(f"<{ROWS}f", *(q * COLUMNS * act_value for q in weight_row))
        if output.raw != canary + expected + canary:
            raise RuntimeError("calculation or output guard mismatch")
        check(api["report_state"](session, c.byref(report)), "report")
        extent = (len(payload) + 63) & ~63 if cycle == 0 else 0
        if (report.code_h2d_bytes, report.code_d2h_bytes, report.pinned_mask, report.pending_mask,
                report.launches, report.allocations, report.releases) != (extent, extent, 1 << pd, 0, 1,
                                                                          3 + bool(extent), 0):
            raise RuntimeError("unexpected registration or data counters")
        emit("cycle_work", cycle=cycle, kernel=kernel.value, compared_words=ROWS, guard_bytes=2 * GUARD,
             previous_handles_rejected=bool(previous_kernel and previous_buffer),
             rss_before_kib=before_rss, output_sha256=hashlib.sha256(output.raw).hexdigest(),
             report=report_fields(report))
    except BaseException:
        if session.value and api["report_state"](session, c.byref(report)) == 0:
            emit("cycle_failure", cycle=cycle, report=report_fields(report))
        raise
    finally:
        if session.value:
            status = api["close"](c.byref(session))
            emit("cycle_close", cycle=cycle, close=status, null=not session.value,
                 elapsed_ns=time.monotonic_ns() - begin_ns, rss_after_kib=rss_kib())
    check(status, "close")
    if session.value:
        raise RuntimeError("successful close returned a live session")
    return kernel.value, ids[0]


def parse_number(value):
    return int(value, 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), required=True)
    parser.add_argument("--ordinal", type=int, required=True)
    parser.add_argument("--generation", type=parse_number, required=True)
    parser.add_argument("--pci", type=parse_number, required=True)
    parser.add_argument("--model", type=parse_number, required=True)
    parser.add_argument("--cycles", type=int, default=64)
    args = parser.parse_args()
    if (args.cycles < 2 or not 0 <= args.ordinal <= 0x7fffffff or not 0 < args.generation < 2**64 or
            not 0 <= args.pci < 2**32 or not 0 <= args.model < 2**64):
        parser.error("invalid grant or cycle count")
    payload = args.image.read_bytes()
    if len(payload) != 3636 or hashlib.sha256(payload).hexdigest() != DECODE_SHA:
        parser.error("SIMD v2 decode image identity differs from the archived admission")
    os.environ["K2RT_V04_RESIDENT_IMAGES"] = "1"
    os.environ["K2RT_V04_RESIDENT_TRACE"] = "1"
    api = load_library(args.provider)
    grant = Grant(args.pd, args.ordinal, args.generation, args.pci, args.model)
    image = Image(SYMBOL, DECODE_SHA.encode(), 0, 4, 16, 7, (U8 * 16)(1, 1, 1, 2, 2, 2, 2))
    emit("start", grant={key: getattr(grant, key) for key, _ in Grant._fields_}, cycles=args.cycles,
         provider_sha256=hashlib.sha256(args.provider.read_bytes()).hexdigest(), image_sha256=DECODE_SHA)
    kernel, data = 0, 0
    for cycle in range(args.cycles):
        kernel, data = run_cycle(api, grant, payload, image, cycle, kernel, data)
    emit("complete", cycles=args.cycles, compared_words=args.cycles * ROWS)


if __name__ == "__main__":
    main()
