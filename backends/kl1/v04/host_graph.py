"""Graph and legacy routes on the archived Rust owner and CPU XRE double."""

import ctypes as c
from hashlib import sha256
import os
from pathlib import Path
from struct import pack
import sys
import threading

from compiler.v04.commands import BUFFER, U32 as SCALAR_U32, Copy, Kernel, Launch, Signature, View, Wait
from compiler.v04.matrix import FC
from examples.kl1_v04.native import (
    Handle, I32, U32, U64, Native, NativeError, counter_delta,
)


GRANTS = [dict(pd=pd, ordinal=pd, generation=40 + pd, pci=0x100, model=0) for pd in range(2)]
ADD = Kernel(Signature("add", (), ()), "add_word", (BUFFER, BUFFER, SCALAR_U32), 4, 16,
             frozenset(), lambda _: (4, 4))
SOURCE, TEMP = View(0, 0, 64, 4), View(0, 0, 68, 4)
BRIDGE, OUTPUT = View(1, 0, 64, 4), View(1, 0, 68, 4)
COMMANDS = (Launch(0, ADD, (SOURCE, TEMP, 17)), Wait(0), Copy(TEMP, BRIDGE),
            Launch(1, ADD, (BRIDGE, OUTPUT, 11)), Wait(1))
MATRIX_ARGS = (View(1, 1, 0, 2048), View(1, 1, 2048, 64), View(1, 1, 2112, 2112),
               View(1, 1, 4224, 4160), 32, 32, 64, 1)
MATRIX = (Launch(1, FC, MATRIX_ARGS), Wait(1))


def expect_error(native, operations, label, code, index):
    try:
        native.execute(operations)
    except NativeError as error:
        assert (error.operation, error.code, error.command_index) == (label, code, index), error
    else:
        raise AssertionError("graph unexpectedly completed")


def setup(library, *, replay):
    native = Native(library, replay=replay)
    native.open(GRANTS)
    for owner in range(2):
        native.allocate(owner, 0, 128)
        native.bind(owner, ADD, dict(sha256=sha256(b"add!").hexdigest(), pc=0), b"add!")
    native.upload(SOURCE, pack("<I", 123))
    native.upload(OUTPUT, pack("<I", 4321))
    if "matrix" in native.functions:
        native.allocate(1, 1, 8384)
    return native


def verify_routes(library):
    graph_id = 0
    expected = None
    for replay in (False, True):
        native = setup(library, replay=replay)
        matrix = "matrix" in native.functions
        commands = COMMANDS + MATRIX if matrix else COMMANDS
        before = native.report()
        native.prevalidate(commands)
        assert native.execution_calls == 0
        assert all(value == 0 for value in counter_delta(before, native.report()).values())
        for _ in range(2):
            before = native.report()
            native.execute(list(commands))
            state = native.report()
            assert state["pending_mask"] == state["failed"] == 0
            stable_counts = {name: value for name, value in counter_delta(before, state).items()
                             if not name.endswith("_ns")}
            output = native.download(OUTPUT)
            assert output == pack("<I", 151)
            if expected is not None:
                assert (stable_counts, output) == expected
            expected = stable_counts, output
        assert native.execution_calls == 2 * (1 if replay else len(commands))
        assert stable_counts["launch_attempts"] == stable_counts["launches"] == 2 + matrix
        assert stable_counts["waits"] == 2 + matrix
        assert stable_counts["copy_bytes"] == stable_counts["h2d_bytes"] == stable_counts["d2h_bytes"] == 4
        if replay:
            graph_id = native.graphs[commands]
            foreign_status = []
            execute = native.functions["graph_execute"]
            thread = threading.Thread(
                target=lambda: foreign_status.append(execute(native.session, graph_id, c.byref(c.c_size_t())))
            )
            thread.start()
            thread.join()
            assert foreign_status == [-4]
            native.lib.k2rt_v04_release.argtypes = Handle, U32, c.POINTER(U64)
            native.lib.k2rt_v04_release.restype = I32
            released = U64(native.buffers[0, 0])
            assert native.lib.k2rt_v04_release(native.session, 0, c.byref(released)) == 0 and not released.value
            expect_error(native, commands, "graph_execute", -1, None)
        assert native.close() == 0

    native = setup(library, replay=True)
    index = c.c_size_t()
    native.prevalidate(COMMANDS)
    assert native.functions["graph_execute"](native.session, graph_id, c.byref(index)) == -1
    assert index.value == c.c_size_t(-1).value
    try:
        native.execute(COMMANDS[:2])
    except ValueError:
        pass
    else:
        raise AssertionError("unprepared command slice unexpectedly completed")

    invalid_launch = Launch(0, ADD, (View(0, 0, 127, 4), TEMP, 17))
    invalid_commands = [invalid_launch, Wait(2)]
    if "matrix" in native.functions:
        invalid_matrix = Launch(1, FC, (View(1, 1, 0, 2047), *MATRIX_ARGS[1:]))
        invalid_commands.append(invalid_matrix)
    for bad_command, operation, status in zip(invalid_commands, ("launch", "wait", "matrix"), (-1, -4, -1)):
        before = native.report()
        try:
            native.prevalidate((*COMMANDS, bad_command))
        except NativeError as error:
            assert (error.operation, error.code, error.command_index) == (operation, status, len(COMMANDS))
        else:
            raise AssertionError("invalid graph unexpectedly prepared")
        assert native.report() == before
    assert native.execution_calls == 0

    # Copy must still honor runtime pending state after a valid launch.
    missing_wait = (COMMANDS[0], *COMMANDS[2:])
    native.prevalidate(missing_wait)
    expect_error(native, missing_wait, "copy", -3, 1)
    state = native.report()
    assert (state["launches"], state["waits"], state["copy_bytes"], state["pending_mask"]) == (1, 0, 0, 1)
    native.call("wait", native.session, 0)
    assert native.close() == 0
    print(f"K2RT_V04_GRAPH_LEGACY_REPLAY_EQUAL matrix={int(matrix)}")


def verify_fault(library, fault):
    native = setup(library, replay=True)
    native.prevalidate(COMMANDS)
    mock = c.CDLL(str(library.parent / "libxpurt.so.1"))
    mock.mock_fault.argtypes = (I32,)
    mock.mock_fault.restype = None
    injection, operation, index, sdk, launch_attempts, launches, waits, ambiguous = {
        "launch": (1, "launch", 0, 993, 1, 0, 0, 1),
        "wait": (6, "wait", 1, 994, 1, 1, 0, 0),
        "copy": (2, "copy", 2, 992, 1, 1, 1, 1),
    }[fault]
    mock.mock_fault(injection)
    expect_error(native, COMMANDS, operation, -6, index)
    state = native.report()
    assert (state["launch_attempts"], state["launches"], state["waits"]) == (launch_attempts, launches, waits)
    assert (state["sdk"], state["pending_mask"], state["ambiguous_mask"], state["copy_bytes"]) == (sdk, 1, ambiguous, 0)
    assert native.execution_calls == 1
    expect_error(native, COMMANDS, "graph_execute", -5, None)
    mock.mock_fault(0)
    assert native.functions["wait"](native.session, 0) == (-6 if fault == "copy" else 0)
    assert native.close() == (-3 if fault == "copy" else -6)
    print(f"K2RT_V04_GRAPH_{fault.upper()}_FAULT_PASS")


def verify_rust_staging(library, operation):
    native = Native(library)
    native.open(GRANTS[:1])
    native.allocate(0, 0, 128)
    view = View(0, 0, 64, 16)
    native.upload(view, b"0123456789abcdef")
    mock = c.CDLL(str(library.parent / "libxpurt.so.1"))
    mock.mock_fault.argtypes, mock.mock_fault.restype = (I32,), None
    mock.mock_transfer_host_address.argtypes, mock.mock_transfer_host_address.restype = (), c.c_size_t
    payload = c.create_string_buffer(b"source sentinel!", view.size)
    args = native.session, *native.location(view), payload, view.size
    api = native.functions[operation]
    assert api(*args) == 0
    assert mock.mock_transfer_host_address() not in (0, c.addressof(payload))
    if operation == "download":
        assert payload.raw == b"0123456789abcdef"
        payload.raw = b"failed sentinel!"
    before = payload.raw
    mock.mock_fault(2)
    assert api(*args) == -6
    # On the failed branch the C caller's temporary buffer stays private.
    # The SDK has the Rust owner's independent staging address.
    assert mock.mock_transfer_host_address() not in (0, c.addressof(payload))
    assert payload.raw == before
    after = native.report()
    assert (after["failed"], after["pending_mask"], after["ambiguous_mask"], after["pinned_mask"], after["sdk"]) == (
        1, 1, 1, 1, 992
    )
    mock.mock_fault(0)
    assert native.functions["wait"](native.session, 0) == -6
    assert native.close() == -3 and native.session.value
    assert mock.mock_transfer_host_address() not in (0, c.addressof(payload))
    print(f"K2RT_V04_RUST_OWNED_{operation.upper()}_STAGING_PASS")


if __name__ == "__main__":
    os.environ["K2RT_V04_RESIDENT_IMAGES"] = "1"
    library = Path(sys.argv[1]).resolve() / "libk2rt-v04-native.so"
    if len(sys.argv) == 2:
        verify_routes(library)
    elif sys.argv[2] in ("upload", "download"):
        verify_rust_staging(library, sys.argv[2])
    else:
        verify_fault(library, sys.argv[2])
