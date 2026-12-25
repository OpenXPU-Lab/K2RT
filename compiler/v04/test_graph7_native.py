"""Run with K2RT_GRAPH7_MOCK_LIBRARY pointing to the CPU-only matrix provider."""

import ctypes as c
from hashlib import sha256
import os
from pathlib import Path
from struct import pack
import unittest

from examples.kl1_v04.native import GraphCommand, I32, U64, Native, NativeError, counter_delta
from .commands import BUFFER, U32, Copy, Kernel, Launch, Signature, View, Wait
from .graph7 import COPY_READ, COPY_WRITE
from .matrix import FC


LIBRARY = os.environ.get("K2RT_GRAPH7_MOCK_LIBRARY")
GRANTS = [dict(pd=i, ordinal=i, generation=40 + i, pci=0x100, model=0) for i in range(2)]
ADD = Kernel(Signature("add", (), ()), "add_word", (BUFFER, BUFFER, U32), 4, 16, frozenset(), lambda _: (4, 4))
SOURCE, TEMP = View(0, 0, 64, 4), View(0, 0, 68, 4)
BRIDGE, OUTPUT = View(1, 0, 64, 4), View(1, 0, 68, 4)
RETURN = View(0, 0, 72, 4)
MATRIX = Launch(0, FC, (View(0, 1, 0, 2048), View(0, 1, 2048, 64), View(0, 1, 2112, 2112),
                        View(0, 1, 4224, 4160), 32, 32, 64, 1))
COMMANDS = (Launch(0, ADD, (SOURCE, TEMP, 17)), Wait(0), Copy(TEMP, BRIDGE),
            MATRIX, Launch(0, ADD, (SOURCE, TEMP, 99)), Launch(1, ADD, (BRIDGE, OUTPUT, 11)),
            Wait(0), Wait(1), Copy(OUTPUT, RETURN))


def setup(overlap):
    os.environ["K2RT_V04_RESIDENT_IMAGES"] = "1"
    native = Native(Path(LIBRARY), replay=True, overlap=overlap)
    native.open(GRANTS)
    for owner in range(2):
        native.allocate(owner, 0, 128)
        native.bind(owner, ADD, dict(sha256=sha256(b"add!").hexdigest(), pc=0), b"add!")
    native.allocate(0, 1, 8384)
    native.upload(SOURCE, pack("<I", 123))
    return native


@unittest.skipUnless(LIBRARY, "requires a CPU-only XDNN/XRE provider")
class NativeOverlapTest(unittest.TestCase):
    def test_same_bytes_and_counters_as_ordered_replay(self):
        outcomes = []
        for overlap in (False, True):
            native = setup(overlap)
            native.prevalidate(COMMANDS)
            before = native.report()
            native.execute(COMMANDS)
            counts = {key: value for key, value in counter_delta(before, native.report()).items()
                      if not key.endswith("_ns")}
            outcomes.append((counts, native.download(TEMP), native.download(RETURN)))
            self.assertEqual(native.execution_calls, 1)
            self.assertEqual((counts["launches"], counts["waits"], counts["h2d_bytes"], counts["d2h_bytes"]),
                             (4, 3, 8, 8))
            self.assertEqual(native.close(), 0)
        self.assertEqual(outcomes[0], outcomes[1])
        self.assertEqual(outcomes[1][1:], (pack("<I", 222), pack("<I", 151)))

    def test_unpaired_nested_and_inconsistent_stages_fail_before_execution(self):
        native = setup(True)
        read = GraphCommand(kind=COPY_READ, pd=0, dst_pd=1, id=native.buffers[0, 0],
                            dst_id=native.buffers[1, 0], offset=64, dst_offset=64, bytes=4)
        write = GraphCommand(kind=COPY_WRITE, pd=0, dst_pd=1, id=native.buffers[0, 0],
                             dst_id=native.buffers[1, 0], offset=64, dst_offset=64, bytes=4)
        other = GraphCommand.from_buffer_copy(write)
        other.dst_offset = 68
        for operations, expected_index in (((read,), 0), ((write,), 0), ((read, read, write), 1), ((read, other), 1)):
            records = (GraphCommand * len(operations))(*operations)
            graph_id, failure = U64(), c.c_size_t()
            self.assertEqual(native.functions["graph_prepare"](native.session, records, len(records),
                                                                c.byref(graph_id), c.byref(failure)), -1)
            self.assertEqual((graph_id.value, failure.value), (0, expected_index))
        self.assertEqual(native.report()["launches"], 0)
        self.assertEqual(native.close(), 0)

    def test_overlap_graph_enqueues_nothing_if_a_previous_call_is_still_pending(self):
        native = setup(True)
        native.prevalidate(COMMANDS)
        native.call("launch", *native.launches[COMMANDS[0]])
        before = native.report()
        with self.assertRaises(NativeError) as caught:
            native.execute(COMMANDS)
        error = caught.exception
        self.assertEqual((error.operation, error.code, error.command_index), ("graph_execute", -3, None))
        self.assertEqual(native.report(), before)
        native.call("wait", native.session, 0)
        self.assertEqual(native.close(), 0)


def fault_control(half):
    native = setup(True)
    native.prevalidate(COMMANDS)
    mock = c.CDLL(str(Path(LIBRARY).parent / "libxpurt.so.1"))
    mock.mock_fault.argtypes, mock.mock_fault.restype = (I32,), None
    inject, expected_sdk = (2, 992) if half == "read" else (9, 998)
    mock.mock_fault(inject)
    try:
        native.execute(COMMANDS)
    except NativeError as exc:
        assert (exc.operation, exc.code, exc.command_index) == ("copy", -6, 2), exc
    else:
        raise AssertionError("injected bridge failure was missed")
    report = native.report()
    assert report["sdk"] == expected_sdk
    assert report["copy_bytes"] == 0
    assert (report["launch_attempts"], report["pending_mask"], report["ambiguous_mask"]) == (
        (1, 1, 1) if half == "read" else (3, 3, 2)
    ), report
    mock.mock_fault(0)
    assert native.functions["wait"](native.session, 0) == (-6 if half == "read" else 0)
    if half == "write":
        assert native.functions["wait"](native.session, 1) == -6
    assert native.close() == -3
    print(f"K2RT_GRAPH7_COPY_{half.upper()}_FAULT_PASS")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] in (["read"], ["write"]):
        fault_control(sys.argv[1])
    else:
        unittest.main()
