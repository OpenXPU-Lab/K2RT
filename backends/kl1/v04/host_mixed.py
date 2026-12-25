"""Offline CL/SDNN registration, stream FIFO and retained-owner checks."""

import ctypes as c
from hashlib import sha256
import os
from pathlib import Path
from struct import pack
import sys

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, View, Wait
from runtime.native import GraphCycle, Image, Native, NativeError, U8, U64, counter_delta


GRANTS = [dict(pd=pd, ordinal=pd, generation=330 + pd, pci=0x100, model=0) for pd in (0, 1)]
KINDS = (BUFFER, BUFFER, U32)
CL = Kernel(Signature("test-add", (), ()), "add_word", KINDS, 4, 16, frozenset(), lambda _: (4, 4))
SDNN = Kernel(Signature("test-multiply", (), ()), "sd_word", KINDS, 4, 1, frozenset(), lambda _: (4, 4))
CL_CODE, SDNN_CODE = b"add!", b"sd!!"
MIXED = "K2RT_V04_MIXED_ENGINES"
SD = "K2RT_V04_ENABLE_SDNN"
RESIDENT = "K2RT_V04_RESIDENT_IMAGES"


def configuration(mixed="1", sdnn="1", resident="1"):
    os.environ.update({MIXED: mixed, SD: sdnn, RESIDENT: resident})


def pin(payload):
    return {"pc": 0, "sha256": sha256(payload).hexdigest()}


def reject(action, code, *, operation=None, index=None):
    try:
        action()
    except NativeError as error:
        assert error.code == code, error
        if operation is not None:
            assert (error.operation, error.command_index) == (operation, index), error
    else:
        raise AssertionError("expected native rejection")


def rejects_python(action):
    try:
        action()
    except ValueError:
        return
    raise AssertionError("expected Python rejection")


def direct_bind(native, pd, kernel, payload, engine):
    image = Image(kernel.symbol.encode(), pin(payload)["sha256"].encode(), 0,
                  kernel.cluster_count, kernel.core_count, len(KINDS), (U8 * 16)(*KINDS))
    entry = "bind_sd" if engine == "sdnn" else "bind"
    native.call(entry, native.session, pd, c.byref(image), c.c_char_p(payload), len(payload), c.byref(U64()))


def mixed_native(library):
    return Native(library, sdnn=True, replay=True, mixed=True)


def fixture(native, pd):
    views = tuple(View(pd, 0, i * 64, 4) for i in range(4))
    native.allocate(pd, 0, 256)
    native.upload(views[0], pack("<I", 2 + pd))
    native.bind(pd, CL, pin(CL_CODE), CL_CODE, engine="cl")
    native.bind(pd, SDNN, pin(SDNN_CODE), SDNN_CODE, engine="sdnn")
    kernels = (CL, SDNN, CL) if pd else (SDNN, CL, SDNN)
    commands = tuple(Launch(pd, k, (src, dst, v)) for k, src, dst, v in
                     zip(kernels, views[:3], views[1:], (3, 4, 5), strict=True))
    return commands, views[0], views[-1]


def enabled(library, mock):
    native = mixed_native(library)
    native.open(GRANTS)
    # A domain-fatal size must be rejected even for a first-time symbol.
    baseline = native.report()
    registered = mock.mock_count(3)
    for kernel, engine in ((CL, "cl"), (SDNN, "sdnn")):
        for size in (16388, 18740):
            reject(lambda: direct_bind(native, 0, kernel, bytes(size), engine), -9)
    assert native.report() == baseline and mock.mock_count(3) == registered
    left, x0, y0 = fixture(native, 0)
    # Attempt same-name registration on the other PD before it has local binds.
    before = native.report()
    registered = mock.mock_count(3)
    reject(lambda: direct_bind(native, 1, CL, CL_CODE, "sdnn"), -9)
    reject(lambda: direct_bind(native, 1, CL, CL_CODE + bytes(4), "cl"), -9)
    assert native.report() == before and mock.mock_count(3) == registered
    right, x1, y1 = fixture(native, 1)
    before = native.report()
    for pd in range(2):
        native.bind(pd, CL, pin(CL_CODE), CL_CODE, engine="cl")
        native.bind(pd, SDNN, pin(SDNN_CODE), SDNN_CODE, engine="sdnn")
        rejects_python(lambda: native.bind(pd, CL, pin(CL_CODE), CL_CODE, engine="sdnn"))
        rejects_python(lambda: native.bind(pd, CL, pin(CL_CODE), CL_CODE, engine="other"))
        reject(lambda: direct_bind(native, pd, SDNN, SDNN_CODE, "cl"), -9)
    assert native.report() == before and mock.mock_count(3) == 4
    assert before["bindings"] == 4 and before["code_h2d_bytes"] == before["code_d2h_bytes"] == 256
    graph = tuple(cmd for pair in zip(left, right, strict=True) for cmd in pair) + (Wait(0), Wait(1))
    native.prevalidate(graph)
    assert native.report() == before
    waits_before = mock.mock_count(9)
    native.execute(graph)
    after = native.report()
    delta = counter_delta(before, after)
    assert delta["launches"] == delta["launch_attempts"] == 6 and delta["waits"] == 2
    assert not any(delta[key] for key in ("h2d_bytes", "d2h_bytes", "copy_bytes", "bindings"))
    assert native.execution_calls == 1 and after["pending_mask"] == after["ambiguous_mask"] == 0
    assert mock.mock_count(9) == waits_before + 2
    assert (native.download(y0), native.download(y1)) == (pack("<I", 50), pack("<I", 29))
    cycle = GraphCycle(native, graph, (x0, x1), (y0, y1))
    before = native.report()
    assert cycle((pack("<I", 8), pack("<I", 7))) == (pack("<I", 140), pack("<I", 45))
    delta = counter_delta(before, native.report())
    assert (delta["h2d_bytes"], delta["d2h_bytes"], delta["launches"], delta["waits"]) == (8, 8, 6, 2)
    assert mock.mock_count(10) == 0
    assert native.close() == 0 and not native.session and mock.mock_count(2) == mock.mock_count(5) == 0
    os.environ[MIXED] = "0"
    old_mode = Native(library, sdnn=True, replay=True)
    reject(lambda: old_mode.open(GRANTS), -4)
    assert not old_mode.session
    configuration()
    reopened = mixed_native(library)
    reopened.open(GRANTS)
    for pd in range(2):
        reopened.bind(pd, CL, pin(CL_CODE), CL_CODE, engine="cl")
        reopened.bind(pd, SDNN, pin(SDNN_CODE), SDNN_CODE, engine="sdnn")
    report = reopened.report()
    assert report["bindings"] == 4 and report["code_h2d_bytes"] == report["code_d2h_bytes"] == 0
    assert mock.mock_count(0) == 2 and mock.mock_count(3) == 4
    assert reopened.close() == 0 and mock.mock_count(2) == mock.mock_count(5) == 0
    print("K2RT_V04_MIXED_FIFO_CYCLE_REOPEN_PASS")


def disabled(library, mock, sd_build):
    if sd_build:
        rejects_python(lambda: Native(library, mixed=True, replay=True))
        rejects_python(lambda: Native(library, mixed=True, sdnn=True))
        native = mixed_native(library)
    else:
        native = Native(library)
    for sdnn, resident in (("0", "1"), ("1", "0")) if sd_build else (("1", "1"),):
        configuration(sdnn=sdnn, resident=resident)
        if sd_build:
            rejects_python(lambda: native.open(GRANTS))
            conventional = Native(library, sdnn=True, replay=True)
        else:
            conventional = native
        reject(lambda: conventional.open(GRANTS), -9)
        assert not conventional.session and mock.mock_count(0) == mock.mock_count(3) == 0
    if sd_build:
        configuration()
        native.open(GRANTS)
        assert native.close() == 0
    print("K2RT_V04_MIXED_OPT_IN_PASS")


def failed(library, mock, alias):
    native = mixed_native(library)
    native.open(GRANTS)
    commands, _, _ = fixture(native, 0)
    if alias:
        mock.mock_fault(11)
        reject(lambda: direct_bind(native, 1, CL, CL_CODE, "cl"), -6)
        state = native.report()
        assert state["failed"] and state["pinned_mask"] == 3 and state["bindings"] == 2
        assert not state["launch_attempts"] and mock.mock_count(5) == 0
    else:
        graph = commands + (Wait(0),)
        native.prevalidate(graph)
        mock.mock_fault(12)
        reject(lambda: native.execute(graph), -6, operation="launch", index=1)
        state = native.report()
        assert (state["launch_attempts"], state["launches"], state["waits"], state["sdk"]) == (2, 1, 0, 993)
        assert state["pending_mask"] == state["ambiguous_mask"] == 1
        reject(lambda: native.execute(graph), -5)
        native.call("wait", native.session, 0)
        assert native.report()["waits"] == 1
    mock.mock_fault(0)
    assert native.close() == -6 and native.session
    assert mock.mock_count(5) == 0
    print("K2RT_V04_MIXED_ALIAS_RETAIN_PASS" if alias else "K2RT_V04_MIXED_LAUNCH_FAULT_DRAIN_PASS")


def main():
    library, mode = Path(sys.argv[1]), sys.argv[2]
    mock = c.CDLL(str(library.parent / "libxpurt.so.1"))
    mock.mock_count.argtypes = (c.c_uint,)
    mock.mock_count.restype = c.c_uint
    mock.mock_fault.argtypes = (c.c_int,)
    mock.mock_fault.restype = None
    mock.mock_mixed_fifo.argtypes = ()
    mock.mock_mixed_fifo.restype = None
    mock.mock_mixed_fifo()
    configuration()
    if mode == "enabled":
        enabled(library, mock)
    elif mode in ("disabled", "no-sd-build"):
        disabled(library, mock, mode == "disabled")
    elif mode in ("launch-fault", "registry-alias"):
        failed(library, mock, mode == "registry-alias")
    else:
        raise ValueError("unknown fixture mode")


if __name__ == "__main__":
    main()
