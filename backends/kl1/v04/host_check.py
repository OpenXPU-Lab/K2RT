"""Host-only ctypes test using the archived Rust core and a CPU XRE double."""
import ctypes as c
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading

U8, U32, U64, I32, H = c.c_uint8, c.c_uint32, c.c_uint64, c.c_int32, c.c_void_p
P = c.POINTER


class Grant(c.Structure):
    _fields_ = [("pd", U32), ("ordinal", I32), ("generation", U64), ("pci", U64), ("model", U64)]


class Image(c.Structure):
    _fields_ = [("symbol", c.c_char_p), ("sha", c.c_char_p), ("pc", U32), ("clusters", U32),
                ("cores", U32), ("arg_count", U32), ("kinds", U8 * 16)]


class Arg(c.Structure):
    _fields_ = [("value", U64), ("offset", U64), ("bytes", U64), ("kind", U32), ("reserved", U32)]


class Report(c.Structure):
    _fields_ = [(n, U64) for n in (
        "h2d_bytes d2h_bytes copy_bytes code_h2d_bytes code_d2h_bytes allocations releases bindings "
        "launch_attempts launches waits alloc_ns upload_ns download_ns bind_ns launch_ns wait_ns").split()]
    _fields_ += [(n, U32) for n in "pd_mask pending_mask ambiguous_mask pinned_mask failed closing pd operation".split()]
    _fields_ += [(n, I32) for n in "status sdk release_status release_sdk".split()]


def load(path):
    native = c.CDLL(str(path / "libk2rt-v04-native.so"))
    mock = c.CDLL(str(path / "libxpurt.so.1"))
    mock.mock_count.argtypes, mock.mock_count.restype = (U32,), U32
    mock.mock_fault.argtypes, mock.mock_fault.restype = (I32,), None
    sig = {
        "open": (P(Grant), c.c_size_t, P(H)), "alloc": (H, U32, U64, P(U64)), "release": (H, U32, P(U64)),
        "upload": (H, U32, U64, U64, H, U64), "download": (H, U32, U64, U64, H, U64),
        "copy": (H, U32, U64, U64, U32, U64, U64, U64), "bind": (H, U32, P(Image), H, c.c_size_t, P(U64)),
        "validate_launch": (H, U32, U64, P(Arg), c.c_size_t), "launch": (H, U32, U64, P(Arg), c.c_size_t),
        "wait": (H, U32), "report_state": (H, P(Report)), "close": (P(H),),
    }
    api = {k: getattr(native, "k2rt_v04_" + k) for k in sig}
    for name, operation in api.items():
        operation.argtypes, operation.restype = sig[name], I32
    return native, api, mock


def test(path):
    os.environ.pop("K2RT_V04_RESIDENT_IMAGES", None)
    _, api, mock = load(path)
    session, report = H(), Report()
    grants = (Grant * 2)(Grant(0, 0, 40, 0x100, 0), Grant(1, 1, 41, 0x100, 0))
    invalid = (Grant * 2)(grants[0], Grant(1, 0, 42, 0x100, 0))
    assert api["open"](invalid, 2, c.byref(session)) == -1 and not session.value
    wrong = (Grant * 2)(grants[0], Grant(1, 1, 42, 0x101, 0))
    assert api["open"](wrong, 2, c.byref(session)) == -4 and session.value and mock.mock_count(0) == 0
    assert api["close"](c.byref(session)) == 0 and not session.value
    assert api["open"](grants, 2, c.byref(session)) == 0 and mock.mock_count(0) == 2
    foreign_thread = []
    thread = threading.Thread(target=lambda: foreign_thread.append(api["wait"](session, 0)))
    thread.start()
    thread.join()
    assert foreign_thread == [-4]
    a, b, k = U64(), U64(), U64()
    for pd, buf in enumerate((a, b)):
        assert api["alloc"](session, pd, 128, c.byref(buf)) == 0
    data = c.create_string_buffer(struct.pack("<I", 123))
    assert api["upload"](session, 0, a.value, 64, data, 4) == 0
    assert api["download"](session, 1, a.value, 64, data, 4) == -1
    assert api["copy"](session, 0, a.value, 64, 1, b.value, 128, 4) == -1
    assert api["copy"](session, 0, a.value, 64, 1, b.value, 64, 4) == 0
    assert api["download"](session, 1, b.value, 64, data, 4) == 0 and data.raw[:4] == struct.pack("<I", 123)

    symbol = c.create_string_buffer(b"add_word")
    image = Image(c.cast(symbol, c.c_char_p), hashlib.sha256(b"add!").hexdigest().encode(), 0, 4, 16, 3,
                  (U8 * 16)(1, 1, 2))
    assert api["bind"](session, 0, c.byref(image), b"nope", 4, c.byref(k)) == -5 and not k.value
    assert api["bind"](session, 0, c.byref(image), b"add!", 4, c.byref(k)) == 0
    symbol.value = b"invalid!"
    args = (Arg * 3)(Arg(a.value, 64, 4, 1, 0), Arg(a.value, 68, 4, 1, 0), Arg(17, 0, 0, 2, 0))
    assert api["validate_launch"](session, 0, k.value, args, 3) == 0
    assert api["validate_launch"](session, 1, k.value, args, 3) == -1
    args[0].offset = 127
    assert api["validate_launch"](session, 0, k.value, args, 3) == -1
    args[0].offset = 64
    assert api["launch"](session, 0, k.value, args, 3) == 0
    assert api["release"](session, 0, c.byref(a)) == -3 and a.value
    assert api["wait"](session, 0) == 0
    assert api["download"](session, 0, a.value, 68, data, 4) == 0 and data.raw[:4] == struct.pack("<I", 140)

    mock.mock_fault(1)
    assert api["launch"](session, 0, k.value, args, 3) == -6
    assert api["report_state"](session, c.byref(report)) == 0
    assert (report.pending_mask, report.ambiguous_mask, report.pinned_mask, report.sdk) == (1, 1, 1, 993)
    assert (report.h2d_bytes, report.d2h_bytes, report.copy_bytes, report.code_h2d_bytes) == (8, 12, 4, 64)
    assert (report.launch_attempts, report.launches, report.waits) == (2, 1, 1)
    assert api["launch"](session, 0, k.value, args, 3) == -5
    mock.mock_fault(6)
    assert api["wait"](session, 0) == -6
    assert api["close"](c.byref(session)) == -3 and session.value
    assert (mock.mock_count(1), mock.mock_count(2)) == (1, 1)
    mock.mock_fault(0)
    assert api["wait"](session, 0) == 0
    assert api["close"](c.byref(session)) == -3 and session.value
    assert api["close"](c.byref(session)) == -3 and (mock.mock_count(1), mock.mock_count(2)) == (2, 1)
    assert api["report_state"](session, c.byref(report)) == 0
    assert (report.pending_mask, report.ambiguous_mask, report.pinned_mask, report.sdk) == (0, 0, 1, 993)

    for fault, pinned, ambiguous in ((2, 1, 1), (3, 0, 0)):
        x, live = U64(), H()
        assert api["open"](grants, 1, c.byref(live)) == 0
        assert api["alloc"](live, 0, 64, c.byref(x)) == 0
        mock.mock_fault(fault)
        assert api["upload"](live, 0, x.value, 0, data, 4) == -6
        assert api["report_state"](live, c.byref(report)) == 0
        assert (report.pending_mask, report.pinned_mask, report.ambiguous_mask) == (1, pinned, ambiguous)
        mock.mock_fault(0)
        assert api["wait"](live, 0) == (-6 if pinned else 0)
        assert api["close"](c.byref(live)) == (-3 if pinned else 0)

    live = H()
    assert api["open"](grants, 1, c.byref(live)) == 0
    mock.mock_fault(5)
    assert api["close"](c.byref(live)) == -7 and live.value
    assert api["report_state"](live, c.byref(report)) == 0
    assert (report.release_status, report.release_sdk, report.pinned_mask) == (-7, 991, 1)
    destroys = mock.mock_count(2)
    assert api["close"](c.byref(live)) == -3 and mock.mock_count(2) == destroys

    live = H()
    mock.mock_fault(4)
    assert api["open"](grants, 1, c.byref(live)) == -6 and live.value
    assert api["report_state"](live, c.byref(report)) == 0 and report.pinned_mask == 1
    assert api["close"](c.byref(live)) == -3 and mock.mock_count(2) == destroys
    print("K2RT_V04_C_RUST_OWNER_HOST_PASS")


if __name__ == "__main__":
    build = Path(sys.argv[1]).resolve()
    if len(sys.argv) > 2:
        from host_resident import test_lifetime

        test_lifetime(build, sys.argv[2])
    else:
        test(build)
        for case in ("reopen", "registration", "launch", "copy", "wait", "release"):
            subprocess.run([sys.executable, "-B", __file__, str(build), case], check=True)
