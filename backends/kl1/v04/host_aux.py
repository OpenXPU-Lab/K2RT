# SPDX-License-Identifier: Apache-2.0
"""C ABI coverage for two independent graph streams on one physical domain."""

from argparse import ArgumentParser
import ctypes as c
import os
from pathlib import Path
from struct import pack, unpack

from compiler.v04.commands import View
from host_cycle import BACKEND, BUSY, DESTROYED, FAILED, FREED, H2D_CALLS, INVALID, INVALID_FREES, UNSUPPORTED
from host_cycle import IO, LAUNCH_CALLS, PREMATURE_D2H, SIZE_MAX, STREAM_CREATED, STREAM_WAITS, steps
from host_graph import ADD, BRIDGE, OUTPUT, SOURCE, TEMP, setup
from runtime.native import Arg, GraphCommand, Handle, I32, U32, U64, counter_delta


LAUNCH, MATRIX, COPY, WAIT, AUX = 1, 2, 3, 4, 7
SRC_AUX, OUT_AUX = View(0, 0, 72, 4), View(0, 0, 76, 4)
MAX_STREAMS, PENDING0, PENDING1 = 11, 12, 13
SENTINEL = b";;;;"


class Fixture:
    def __init__(self, folder):
        self.native = setup(folder / "libk2rt-v04-native.so", replay=True)
        self.mock = c.CDLL(str(folder / "libxpurt.so.1"))
        self.mock.mock_count.argtypes, self.mock.mock_count.restype = (U32,), U32
        for name in ("mock_fault", "mock_fail_wait_at", "mock_fail_launch_at"):
            fn = getattr(self.mock, name)
            fn.argtypes, fn.restype = (U32,), None
        self.mock.mock_mixed_fifo.argtypes, self.mock.mock_mixed_fifo.restype = (), None
        self.mock.mock_mixed_fifo()
        self.cycle = self.native.lib.k2rt_v04_graph_cycle
        self.cycle.argtypes = Handle, U64, c.POINTER(IO), c.c_size_t, c.c_size_t, c.POINTER(c.c_size_t)
        self.cycle.restype = I32
        self.main = self.launch(SOURCE, TEMP, 17)
        self.aux = self.launch(SRC_AUX, OUT_AUX, 21, kind=AUX)
        self.remote = self.launch(BRIDGE, OUTPUT, 11)
        self.wait0 = GraphCommand(kind=WAIT, pd=0)
        self.wait1 = GraphCommand(kind=WAIT, pd=1)
        self.inputs = (SOURCE, SRC_AUX, BRIDGE)
        self.outputs = (TEMP, OUT_AUX, OUTPUT)
        for view in (SRC_AUX, BRIDGE):
            self.native.upload(view, bytes(4))

    def launch(self, src, dst, amount, *, kind=LAUNCH):
        pd = src.owner
        image = self.native.kernels[pd, ADD.symbol].handle
        cmd = GraphCommand(kind=kind, pd=pd, arg_count=3, id=image)
        pointers = [Arg(self.native.location(view)[1], view.offset, view.size, 1, 0) for view in (src, dst)]
        cmd.args[:3] = (*pointers, Arg(amount, 0, 0, 2, 0))
        return cmd

    def prepare(self, commands):
        args = (GraphCommand * len(commands))(*commands)
        index, handle = c.c_size_t(), U64()
        code = self.native.functions["graph_prepare"](self.native.session, args, len(args), c.byref(handle), c.byref(index))
        return code, index.value, handle.value

    def execute(self, graph):
        index = c.c_size_t()
        result = self.native.functions["graph_execute"](self.native.session, graph, c.byref(index))
        return result, index.value

    def cycle_once(self, graph, values, *, single=False):
        in_views, out_views = (self.inputs[:2], self.outputs[:2]) if single else (self.inputs, self.outputs)
        host_in = [c.create_string_buffer(pack("<I", value), 4) for value in values]
        host_out = [c.create_string_buffer(SENTINEL, 4) for _ in out_views]
        io = (IO * (len(in_views) + len(out_views)))(*(
            IO(view.owner, 0, self.native.location(view)[1], view.offset, view.size, c.addressof(host))
            for view, host in zip((*in_views, *out_views), (*host_in, *host_out), strict=True)))
        index = c.c_size_t()
        result = self.cycle(self.native.session, graph, io, len(io), len(in_views), c.byref(index))
        return (result, index.value), tuple(out.raw for out in host_out)

    def counters(self):
        return tuple(self.mock.mock_count(i) for i in range(14))


def verify_ready(f):
    before, sdk_before = f.native.report(), f.counters()
    rc, index, graph = f.prepare((f.main, f.aux, f.remote, f.wait1, f.wait0))
    assert (rc, index) == (0, SIZE_MAX) and graph
    assert f.native.report() == before and f.counters() == sdk_before
    for values in ((10, 40, 7), (29, 53, 7)):
        start, start_sdk = f.native.report(), f.counters()
        result, output = f.cycle_once(graph, values)
        assert result == (0, SIZE_MAX)
        assert tuple(unpack("<I", blob)[0] for blob in output) == (values[0] + 17, values[1] + 21, 18)
        state, sdk = f.native.report(), f.counters()
        delta = counter_delta(start, state)
        assert tuple(delta[k] for k in ("h2d_bytes", "d2h_bytes", "launches", "waits")) == (12, 12, 3, 3)
        assert sdk[STREAM_CREATED] == sdk_before[STREAM_CREATED] + 1
        assert sdk[STREAM_WAITS] - start_sdk[STREAM_WAITS] == 3
        assert sdk[MAX_STREAMS] == 2 and sdk[PENDING0] == sdk[PENDING1] == sdk[PREMATURE_D2H] == 0
        assert state["pending_mask"] == state["ambiguous_mask"] == 0
    # A legacy graph on the same provider continues to wait only its primary stream.
    assert f.native.report()["waits"] == 6
    rc, index, ordinary = f.prepare((f.main, f.wait0))
    assert (rc, index) == (0, SIZE_MAX) and f.execute(ordinary) == (0, SIZE_MAX)
    assert f.native.report()["waits"] == 7
    sdk = f.counters()
    assert f.native.close() == 0 and not f.native.session
    assert f.counters()[DESTROYED] == sdk[DESTROYED] + 1
    assert f.counters()[FREED] == sdk[FREED] + 2


def verify_rejections(f):
    read_overlap = f.launch(SOURCE, OUT_AUX, 19, kind=AUX)
    partial_overlap = f.launch(View(0, 0, 66, 4), OUT_AUX, 19, kind=AUX)
    out_of_range = f.launch(View(0, 0, 126, 4), OUT_AUX, 19, kind=AUX)
    copy = GraphCommand(kind=COPY, pd=0, id=f.native.location(SOURCE)[1], offset=64,
                        dst_pd=1, dst_id=f.native.location(BRIDGE)[1], dst_offset=64, bytes=4)
    before, sdk = f.native.report(), f.counters()
    for commands, index in (((f.main, read_overlap, f.wait0), 1),
                            ((partial_overlap, f.main, f.wait0), 1),
                            ((f.main, out_of_range, f.wait0), 1),
                            ((f.main, f.aux), 0), ((f.main, f.aux, f.wait0, f.wait0), 3),
                            ((f.main, f.aux, f.wait0, f.remote, f.wait1), 3),
                            ((f.main, f.aux, f.wait1, f.wait0), 2),
                            ((f.main, f.aux, copy, f.wait0), 2)):
        assert f.prepare(commands) == (INVALID, index, 0), commands
    assert f.prepare((f.main, f.aux, GraphCommand(kind=MATRIX, pd=0), f.wait0)) == (UNSUPPORTED, 2, 0)
    assert f.native.report() == before and f.counters() == sdk
    rc, _, graph = f.prepare((f.main, f.aux, f.remote, f.wait1, f.wait0))
    assert rc == 0
    rc, _, pending = f.prepare((f.remote,))
    assert rc == 0 and f.execute(pending) == (0, SIZE_MAX)
    before, sdk = f.native.report(), f.counters()
    assert f.execute(graph) == (BUSY, SIZE_MAX)
    assert f.native.report() == before and f.counters() == sdk
    f.native.call("wait", f.native.session, 1)
    assert f.execute(graph) == (0, SIZE_MAX)
    assert f.native.close() == 0


def verify_both(f):
    remote_aux_src, remote_aux_out = View(1, 0, 72, 4), View(1, 0, 76, 4)
    remote_aux = f.launch(remote_aux_src, remote_aux_out, 41, kind=AUX)
    inputs = (*f.inputs, remote_aux_src)
    outputs = (*f.outputs, remote_aux_out)
    words = (81, 71, 61, 51)
    for view, value in zip(inputs, words, strict=True):
        f.native.upload(view, pack("<I", value))
    sdk = f.counters()
    rc, index, graph = f.prepare((f.main, remote_aux, f.aux, f.remote, f.wait0, f.wait1))
    assert (rc, index) == (0, SIZE_MAX) and f.counters() == sdk
    before = f.native.report()
    assert f.execute(graph) == (0, SIZE_MAX)
    counts = counter_delta(before, f.native.report())
    assert (counts["launches"], counts["waits"]) == (4, 4)
    after = f.counters()
    assert after[STREAM_CREATED] == sdk[STREAM_CREATED] + 2 and after[PENDING0] == after[PENDING1] == 0
    assert tuple(unpack("<I", f.native.download(view))[0] for view in outputs) == (98, 92, 72, 92)
    assert f.native.close() == 0 and f.counters()[DESTROYED] == after[DESTROYED] + 2


def verify_fault(f, mode):
    rc, _, graph = f.prepare((f.main, f.aux, f.wait0))
    assert rc == 0
    count = f.counters()
    if mode == "aux-launch":
        f.mock.mock_fail_launch_at(count[LAUNCH_CALLS] + 2)
        index, operation, launch, waits, pending, ambiguous = 1, 9, 2, 0, 2, 1
    elif mode in ("main-wait", "aux-wait"):
        f.mock.mock_fail_wait_at(count[STREAM_WAITS] + (1 if mode == "main-wait" else 2))
        index, operation, launch, waits, pending, ambiguous = 2, 10, 2, 2, 1, 0
    else:
        f.mock.mock_fault(4 if mode == "create-uncertain" else 13)
        index, operation, launch, waits, pending, ambiguous = 1, 2, 1, 0, 1, 0
    result, outputs = f.cycle_once(graph, (100, 200), single=True)
    assert result == (BACKEND, index) and outputs == (SENTINEL, SENTINEL)
    state, sdk = f.native.report(), f.counters()
    assert (state["failed"], state["operation"], state["pending_mask"], state["ambiguous_mask"]) == (1, operation, 1, ambiguous)
    assert steps(count, sdk)[H2D_CALLS:PREMATURE_D2H + 1] == (2, 0, launch, waits, 0)
    assert sdk[PENDING0] == pending and sdk[PENDING1] == 0
    assert f.execute(graph) == (FAILED, SIZE_MAX)
    assert f.native.close() == BUSY and f.native.session
    held = f.counters()
    assert held[DESTROYED] == sdk[DESTROYED] and held[FREED] == sdk[FREED] + 1
    assert f.native.functions["wait"](f.native.session, 0) == 0
    state, drained = f.native.report(), f.counters()
    assert state["pending_mask"] == state["ambiguous_mask"] == 0
    assert drained[PENDING0] == 0 and drained[STREAM_WAITS] == held[STREAM_WAITS] + pending
    uncertain = mode in ("create-uncertain", "alias")
    assert f.native.close() == (BUSY if uncertain else BACKEND)
    final = f.counters()
    assert final[INVALID_FREES] == 0
    assert final[FREED] == held[FREED] + int(not uncertain)
    assert final[DESTROYED] == held[DESTROYED] + int(not uncertain)
    assert f.native.close() == (BUSY if uncertain else BACKEND) and f.counters() == final


def verify_destroy_failure(f):
    rc, _, graph = f.prepare((f.main, f.aux, f.wait0))
    assert rc == 0 and f.execute(graph) == (0, SIZE_MAX)
    before = f.counters()
    f.mock.mock_fault(5)
    assert f.native.close() < 0 and f.native.session
    state, after = f.native.report(), f.counters()
    assert state["operation"] == 11 and state["release_sdk"] == 991 and state["pinned_mask"] & 1
    assert after[DESTROYED] == before[DESTROYED] + 1 and after[FREED] == before[FREED] + 1
    assert f.native.close() == BUSY and after == f.counters()


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("provider", type=Path)
    cli.add_argument("case", choices=("ready", "both", "reject", "main-wait", "aux-wait", "aux-launch",
                                      "create-uncertain", "alias", "destroy"))
    args = cli.parse_args()
    os.environ["K2RT_V04_RESIDENT_IMAGES"] = "1"
    fixture = Fixture(args.provider.resolve(strict=True))
    action = {"ready": verify_ready, "both": verify_both, "reject": verify_rejections, "destroy": verify_destroy_failure}.get(args.case)
    if action is None:
        verify_fault(fixture, args.case)
    else:
        action(fixture)
    print(f"K2RT_V04_GRAPH_AUX_{args.case.upper().replace('-', '_')}_HOST_PASS")


if __name__ == "__main__":
    main()
