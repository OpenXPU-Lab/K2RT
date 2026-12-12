"""Offline lifecycle controls for the archived Rust owner and CPU XRE double."""

import ctypes as c
from _ctypes import dlclose
import hashlib
import os
import struct
import threading

from host_check import Arg, Grant, H, Image, Report, U8, U64, load


PAYLOAD = b"add!"
NAME = b"add_word"
GRANTS = (Grant * 2)(Grant(0, 0, 40, 0x100, 0), Grant(1, 1, 41, 0x100, 0))


def bind(api, session, payload=PAYLOAD, name=NAME, cores=16, kinds=(1, 1, 2)):
    image = Image(name, hashlib.sha256(payload).hexdigest().encode(), 0, 4, cores, len(kinds), (U8 * 16)(*kinds))
    kernel = U64()
    rc = api["bind"](session, 0, c.byref(image), payload, len(payload), c.byref(kernel))
    return rc, kernel.value


def allocate(api, session, pd=0):
    handle = U64()
    assert api["alloc"](session, pd, 64, c.byref(handle)) == 0 and handle.value
    return handle.value


def state(api, session):
    result = Report()
    assert api["report_state"](session, c.byref(result)) == 0
    return result


def verify_reopen(path, native, api, mock):
    last, previous_data = 0, 0
    all_buffers = set()
    for cycle in range(80):
        live, unsupported = H(), H()
        assert api["open"](GRANTS, 2, c.byref(live)) == 0
        assert api["open"](GRANTS, 2, c.byref(unsupported)) == -3 and not unsupported.value
        data, other = allocate(api, live), allocate(api, live, 1)
        assert data != other and all_buffers.isdisjoint((data, other))
        all_buffers.update((data, other))
        rc, kernel = bind(api, live)
        assert rc == 0 and kernel > last and bind(api, live) == (0, kernel)
        if cycle == 1:
            assert bind(api, live, b"alt!") == (-9, 0)
            assert bind(api, live, cores=15) == (-9, 0)
            assert bind(api, live, kinds=(1, 2, 3)) == (-9, 0)
        payload = struct.pack("<I", 80 + cycle)
        assert api["upload"](live, 0, data, 4, payload, 4) == 0
        assert api["upload"](live, 1, other, 0, payload, 4) == 0
        args = (Arg * 3)(Arg(data, 4, 4, 1, 0), Arg(data, 16, 4, 1, 0), Arg(19, 0, 0, 2, 0))
        assert api["validate_launch"](live, 0, last, args, 3) == -1
        if previous_data:
            stale = U64(previous_data)
            assert api["upload"](live, 0, stale.value, 0, payload, 4) == -1
            assert api["release"](live, 0, c.byref(stale)) == -1 and stale.value == previous_data
            args[0].value = previous_data
            assert api["validate_launch"](live, 0, kernel, args, 3) == -1
            args[0].value = data
        assert api["launch"](live, 0, kernel, args, 3) == 0
        if cycle == 0:
            assert api["close"](c.byref(live)) == -3 and live.value
        assert api["wait"](live, 0) == 0
        if cycle:
            readback = c.create_string_buffer(4)
            assert api["download"](live, 0, data, 16, readback, 4) == 0
            assert readback.raw == struct.pack("<I", 99 + cycle)
        report = state(api, live)
        extent = 0 if cycle else 64
        assert (report.code_h2d_bytes, report.code_d2h_bytes, report.bindings, report.pinned_mask) == (extent, extent, 1, 1)
        assert api["close"](c.byref(live)) == 0 and not live.value
        assert tuple(mock.mock_count(i) for i in range(6)) == (cycle + 2, 2 * (cycle + 1), cycle + 1,
                                                              1, 2 * (cycle + 1) + 1, 0)
        last, previous_data = kernel, data
        if cycle == 0:
            dlclose(native._handle)
            retained = c.CDLL(str(path / "libk2rt-v04-native.so"), mode=os.RTLD_NOLOAD | os.RTLD_NOW)
            dlclose(retained._handle)
            native, api, mock = load(path)

    live = H()
    changed = (Grant * 2)(GRANTS[0], Grant(1, 1, 42, 0x100, 0))
    assert api["open"](changed, 2, c.byref(live)) == -4 and not live.value
    assert api["open"](GRANTS, 1, c.byref(live)) == -4 and not live.value
    thread_status = []
    thread = threading.Thread(target=lambda: thread_status.append(api["open"](GRANTS, 2, c.byref(live))))
    thread.start()
    thread.join()
    assert thread_status == [-4] and not live.value
    child = os.fork()
    if not child:
        result = api["open"](GRANTS, 2, c.byref(live))
        os._exit(0 if result == -4 and not live.value else 1)
    assert os.waitpid(child, 0)[1] == 0
    os.environ.pop("K2RT_V04_RESIDENT_IMAGES")
    assert api["open"](GRANTS, 2, c.byref(live)) == -4 and not live.value
    os.environ["K2RT_V04_RESIDENT_IMAGES"] = "1"
    reverse = (Grant * 2)(GRANTS[1], GRANTS[0])
    assert api["open"](reverse, 2, c.byref(live)) == 0
    assert bind(api, live, b"add!" * (4 * 1024 * 1024 + 1), b"huge") == (-9, 0)
    assert bind(api, live, PAYLOAD, b"X" * 256) == (-9, 0)
    for index in range(1, 32):
        assert bind(api, live, name=f"program{index}".encode())[0] == 0
    assert bind(api, live, name=b"overflow") == (-8, 0)
    assert bind(api, live)[0] == 0
    assert api["close"](c.byref(live)) == 0 and not live.value
    assert mock.mock_count(3) == 32 and mock.mock_count(5) == 0


def verify_fault(api, mock, case):
    live, retry = H(), H()
    assert api["open"](GRANTS, 1, c.byref(live)) == 0
    data = allocate(api, live)
    injection, sdk = {"registration": (7, 997), "launch": (1, 993), "copy": (2, 992),
                      "wait": (3, 994), "release": (8, 996)}[case]
    if case in ("launch", "release"):
        rc, kernel = bind(api, live)
        assert rc == 0
    mock.mock_fault(injection)
    if case == "launch":
        args = (Arg * 3)(Arg(data, 0, 4, 1, 0), Arg(data, 16, 4, 1, 0), Arg(99, 0, 0, 2, 0))
        assert api["launch"](live, 0, kernel, args, 3) == -6
    elif case == "release":
        assert api["close"](c.byref(live)) == -7 and live.value
    else:
        assert bind(api, live) == (-6, 0)
    assert state(api, live).sdk == sdk
    assert api["open"](GRANTS, 1, c.byref(retry)) == -5 and not retry.value
    if case in ("launch", "copy", "wait"):
        assert api["close"](c.byref(live)) == -3 and live.value
        assert mock.mock_count(1) == 0
    mock.mock_fault(0)
    if case == "copy":
        assert api["wait"](live, 0) == -6
        assert api["close"](c.byref(live)) == -3 and live.value
        assert mock.mock_count(1) == mock.mock_count(2) == 0
    elif case == "release":
        assert api["close"](c.byref(live)) == -3 and live.value
        assert mock.mock_count(1) == 1 and mock.mock_count(2) == 0
    else:
        assert api["wait"](live, 0) == 0
        assert api["close"](c.byref(live)) == -6 and live.value
        assert state(api, live).sdk == sdk
        assert (mock.mock_count(1), mock.mock_count(2)) == ((2, 1) if case == "wait" else (1, 0))
    assert api["open"](GRANTS, 1, c.byref(retry)) == -5 and not retry.value
    assert mock.mock_count(5) == 0


def test_lifetime(path, case):
    os.environ["K2RT_V04_RESIDENT_IMAGES"] = "1"
    native, api, mock = load(path)
    if case == "reopen":
        verify_reopen(path, native, api, mock)
    else:
        verify_fault(api, mock, case)
    print(f"K2RT_V04_RESIDENT_{case.upper()}_HOST_PASS")
