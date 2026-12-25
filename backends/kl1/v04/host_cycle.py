# SPDX-License-Identifier: Apache-2.0
"""Exercise the C graph-cycle ABI on the CPU XRE double."""

from argparse import ArgumentParser
import ctypes as c
import os
from pathlib import Path
from struct import pack
from threading import Thread

from compiler.v04.commands import Launch, Wait
from host_graph import ADD, BRIDGE, COMMANDS, OUTPUT, SOURCE, TEMP, setup
from runtime.native import Handle, I32, U32, U64, counter_delta


INVALID, BUSY, OWNER, FAILED, BACKEND, UNSUPPORTED = -1, -3, -4, -5, -6, -9
UPLOAD, DOWNLOAD, LAUNCH, WAIT = 4, 5, 9, 10
SIZE_MAX = c.c_size_t(-1).value
STREAM_CREATED, FREED, DESTROYED, REGISTERED, ALLOCATED, INVALID_FREES = range(6)
H2D_CALLS, D2H_CALLS, LAUNCH_CALLS, STREAM_WAITS, PREMATURE_D2H = range(6, 11)
COUNTERS = range(11)
LAUNCHES = (Launch(0, ADD, (SOURCE, TEMP, 17)), Launch(1, ADD, (BRIDGE, OUTPUT, 11)))
GRAPH = (*LAUNCHES, Wait(0), Wait(1))
VIEWS = (SOURCE, BRIDGE, TEMP, OUTPUT)
SENTINEL = b"???!"


class IO(c.Structure):
    _fields_ = [("pd", U32), ("reserved", U32), ("id", U64), ("offset", U64),
                ("bytes", U64), ("host", c.c_void_p)]


class Fixture:
    def __init__(self, folder):
        self.native = setup(folder / "libk2rt-v04-native.so", replay=True)
        self.cycle = self.native.lib.k2rt_v04_graph_cycle
        self.cycle.argtypes = Handle, U64, c.POINTER(IO), c.c_size_t, c.c_size_t, c.POINTER(c.c_size_t)
        self.cycle.restype = I32
        self.mock = c.CDLL(str(folder / "libxpurt.so.1"))
        self.mock.mock_fault.argtypes, self.mock.mock_fault.restype = (I32,), None
        self.mock.mock_count.argtypes, self.mock.mock_count.restype = (U32,), U32
        self.outputs = [c.create_string_buffer(SENTINEL, 4), c.create_string_buffer(SENTINEL, 4)]
        self.set_inputs(172, 203)
        self.graph = self.prepare(GRAPH)

    def set_inputs(self, left, right):
        self.inputs = [c.create_string_buffer(pack("<I", value), 4) for value in (left, right)]

    def prepare(self, graph):
        self.native.prevalidate(graph)
        return self.native.graphs[graph]

    def descriptors(self):
        return (IO * 4)(*(IO(view.owner, 0, self.native.buffers[view.owner, view.allocation],
                             view.offset, view.size, c.addressof(host))
                          for view, host in zip(VIEWS, (*self.inputs, *self.outputs), strict=True)))

    def run(self, descriptors, *, graph=None, count=4, inputs=2):
        failed = c.c_size_t(0)
        rc = self.cycle(self.native.session, self.graph if graph is None else graph, descriptors,
                        count, inputs, c.byref(failed))
        return rc, failed.value

    def counters(self):
        return tuple(self.mock.mock_count(i) for i in COUNTERS)

    def output_bytes(self):
        return tuple(host.raw for host in self.outputs)


def steps(before, after):
    return tuple(y - x for x, y in zip(before, after, strict=True))


def verify_ready(folder):
    f = Fixture(folder)
    native = f.native
    for values in ((172, 203), (71, 3705)):
        f.set_inputs(*values)
        before, sdk_before = native.report(), f.counters()
        assert f.run(f.descriptors()) == (0, SIZE_MAX)
        assert f.output_bytes() == (pack("<I", values[0] + 17), pack("<I", values[1] + 11))
        state = native.report()
        counts = counter_delta(before, state)
        assert tuple(counts[k] for k in ("h2d_bytes", "d2h_bytes", "launch_attempts", "launches", "waits",
                                         "allocations", "releases", "bindings")) == (8, 8, 2, 2, 2, 0, 0, 0)
        assert (state["failed"], state["pending_mask"], state["ambiguous_mask"]) == (0, 0, 0)
        assert steps(sdk_before, f.counters())[H2D_CALLS:] == (2, 2, 2, 2, 0)
    before, slots = f.counters(), len(native.extents)
    assert native.close() == 0 and not native.session.value
    after = f.counters()
    assert after[FREED] - before[FREED] == slots
    assert tuple(after[i] - before[i] for i in (STREAM_CREATED, DESTROYED, REGISTERED, ALLOCATED, INVALID_FREES)) == (0,) * 5


def verify_rejections(folder):
    f = Fixture(folder)
    native = f.native
    missing_wait = f.prepare((*LAUNCHES, Wait(0)))
    copy = f.prepare(COMMANDS)
    one_pd = f.prepare((LAUNCHES[0], Wait(0)))
    inert = f.prepare((Wait(0), Wait(1)))
    before, sdk_before = native.report(), f.counters()
    for graph, code in ((missing_wait, INVALID), (copy, UNSUPPORTED), (one_pd, INVALID), (inert, INVALID), (0, INVALID)):
        assert f.run(f.descriptors(), graph=graph) == (code, SIZE_MAX)
    for field, value, code in (("reserved", 1, INVALID), ("pd", 2, OWNER), ("id", 0, INVALID),
                               ("offset", SIZE_MAX, INVALID), ("bytes", 0, INVALID),
                               ("bytes", 120, INVALID), ("host", None, INVALID)):
        descriptors = f.descriptors()
        setattr(descriptors[-1], field, value)
        assert f.run(descriptors) == (code, SIZE_MAX), field
    descriptors = f.descriptors()
    for count, inputs in ((0, 0), (4, 0), (4, 4), (SIZE_MAX // c.sizeof(IO) + 1, 2)):
        assert f.run(descriptors, count=count, inputs=inputs) == (INVALID, SIZE_MAX)
    assert f.run(None) == (INVALID, SIZE_MAX)
    assert f.cycle(native.session, f.graph, descriptors, 4, 2, None) == INVALID
    foreign = []
    job = Thread(target=lambda: foreign.append(f.run(descriptors)))
    job.start()
    job.join()
    assert foreign == [(OWNER, SIZE_MAX)]
    assert native.report() == before and f.counters() == sdk_before and f.output_bytes() == (SENTINEL,) * 2

    live = (LAUNCHES[0],)
    f.prepare(live)
    native.execute(live)
    before, sdk_before = native.report(), f.counters()
    assert before["pending_mask"] == 1 and f.run(descriptors) == (BUSY, SIZE_MAX)
    assert native.report() == before and f.counters() == sdk_before
    native.call("wait", native.session, 0)

    release = native.lib.k2rt_v04_release
    release.argtypes, release.restype = (Handle, U32, c.POINTER(U64)), I32
    allocation = U64(native.buffers[0, 0])
    assert release(native.session, 0, c.byref(allocation)) == 0 and allocation.value == 0
    before, sdk_before = native.report(), f.counters()
    assert f.run(descriptors) == (INVALID, SIZE_MAX)
    assert native.report() == before and f.counters() == sdk_before
    assert native.close() == 0 and not native.session.value


def verify_fault(folder, mode):
    f = Fixture(folder)
    native = f.native
    # injection, graph command index, provider operation, SDK error,
    # pending/ambiguous masks, successful H2D/D2H, XRE attempts
    faults = {
        "upload": (10, SIZE_MAX, UPLOAD, 992, 2, 2, 4, 0, (2, 0, 0, 0, 0)),
        "upload-wait": (3, SIZE_MAX, UPLOAD, 994, 1, 0, 0, 0, (1, 0, 0, 0, 0)),
        "launch": (1, 0, LAUNCH, 993, 1, 1, 8, 0, (2, 0, 1, 0, 0)),
        "wait": (6, 2, WAIT, 994, 3, 0, 8, 0, (2, 0, 2, 1, 0)),
        "download": (9, SIZE_MAX, DOWNLOAD, 992, 2, 2, 8, 4, (2, 2, 2, 2, 0)),
    }
    injection, index, operation, sdk, pending, ambiguous, h2d, d2h, attempts = faults[mode]
    before, sdk_before = native.report(), f.counters()
    f.mock.mock_fault(injection)
    assert f.run(f.descriptors()) == (BACKEND, index)
    state = native.report()
    assert (state["failed"], state["status"], state["operation"], state["sdk"], state["pending_mask"],
            state["ambiguous_mask"], state["pinned_mask"]) == (1, BACKEND, operation, sdk, pending, ambiguous, 3)
    counts = counter_delta(before, state)
    assert (counts["h2d_bytes"], counts["d2h_bytes"], counts["allocations"], counts["releases"]) == (h2d, d2h, 0, 0)
    assert steps(sdk_before, f.counters())[H2D_CALLS:] == attempts
    gold = (pack("<I", 189), SENTINEL) if mode == "download" else (SENTINEL,) * 2
    assert f.output_bytes() == gold
    blocked = f.counters()
    assert f.run(f.descriptors()) == (FAILED, SIZE_MAX)
    assert f.counters() == blocked

    f.mock.mock_fault(0)
    assert native.close() == BUSY and native.session.value
    closed = f.counters()
    slots = tuple(sum(key[0] == pd for key in native.extents) for pd in range(2))
    assert closed[FREED] - blocked[FREED] == sum(count for pd, count in enumerate(slots) if not pending & (1 << pd))
    uncertain = mode in ("upload", "download")
    for pd in range(2):
        if pending & (1 << pd):
            assert native.functions["wait"](native.session, pd) == (BACKEND if uncertain else 0)
    assert native.close() == (BUSY if uncertain else BACKEND) and native.session.value
    drained = f.counters()
    if uncertain:
        assert drained[FREED] == closed[FREED]
    else:
        assert native.report()["pending_mask"] == native.report()["ambiguous_mask"] == 0
        assert drained[FREED] - blocked[FREED] == sum(slots)
    assert drained[INVALID_FREES] == 0 and drained[REGISTERED] == blocked[REGISTERED]
    assert native.close() == (BUSY if uncertain else BACKEND) and f.counters() == drained


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("provider", type=Path)
    parser.add_argument("case", choices=("ready", "reject", "upload", "upload-wait", "launch", "wait", "download"))
    args = parser.parse_args()
    os.environ["K2RT_V04_RESIDENT_IMAGES"] = "1"
    folder = args.provider.resolve(strict=True)
    if args.case == "ready":
        verify_ready(folder)
    elif args.case == "reject":
        verify_rejections(folder)
    else:
        verify_fault(folder, args.case)
    print(f"K2RT_V04_GRAPH_CYCLE_{args.case.upper().replace('-', '_')}_HOST_PASS")


if __name__ == "__main__":
    main()
