# SPDX-License-Identifier: Apache-2.0
"""Lower the published layer inventory to real Native17 records without a device."""
from pathlib import Path
import ctypes as c
import json
from types import SimpleNamespace

from compiler.v04.commands import View, BUFFER, U32
from runtime.native17 import Native17 as Native, GraphCommand17 as GraphCommand
from runtime.native import GRAPH_LAUNCH, GRAPH_WAIT, U64
import gdn_middle
import plan


def check(p, pd, parity):
    arenas = {k: View(pd, i, 256, n) for i, (k,n) in enumerate(p.bytes.items(), 1)}
    caps = {(pd,v.allocation): v.size + 512 for v in arenas.values()}
    views = p.views(arenas, parity)
    ops = p.commands(views, caps, pd)
    n = object.__new__(Native)
    n.buffers = {(pd,i): 80+i for i in range(1,4)}
    n.kernels = {}
    n.session = None
    n.replay, n.overlap = True, False
    n.graphs, n.launches, n._graph_sequence_ids = {}, {}, {}
    for op in ops[:-1]:
        k = op.kernel
        abi = (k.cluster_count, k.core_count, tuple(k.kinds))
        record = n.kernels.setdefault((pd,k.symbol), SimpleNamespace(abi=abi,handle=len(n.kernels)+1))
        assert record.abi == abi
    assert len(n.kernels) == len(p.projection.IMAGES)+4
    calls = []
    def prepare(session, records, count, h, err):
        assert count == len(ops) and c.sizeof(GraphCommand) == 600
        assert records[count-1].kind == GRAPH_WAIT and records[count-1].pd == pd
        for i, op in enumerate(ops[:-1]):
            r = records[i]
            assert r.pd == pd and r.kind == GRAPH_LAUNCH
            assert r.id == n.kernels[pd,op.kernel.symbol].handle
            assert r.arg_count == len(op.arguments)
            for j, a in enumerate(op.arguments):
                v = r.args[j]
                expected = (U32,a,0,0) if type(a) is int else (BUFFER,80+a.allocation,a.offset,a.size)
                assert (v.kind,v.value,v.offset,v.bytes) == expected
        calls.append(count)
        c.cast(h,c.POINTER(U64))[0] = 7
        return 0
    n.functions = {"graph_prepare":prepare}
    n.prevalidate(ops)
    n.prevalidate(ops)
    assert calls == [len(ops)]
    for role in p.status_roles():
        assert views[role].size in (512,1024,4096)
    for name in arenas:
        v = arenas[name]
        try:
            p.views(dict(arenas, **{name:View(pd,v.allocation,256,v.size-1)}),parity)
        except ValueError:
            pass
        else:
            raise AssertionError(name)
    return len(ops)-1


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    layers = json.loads(Path(__file__).with_name("geometry.json").read_bytes())["layers"]
    assert len(layers) == len({v["layer"] for v in layers}) == 30
    result = []
    for item in layers:
        p = plan.layer(item, gdn_middle)
        counts = {check(p,pd,parity) for pd in (0,1) for parity in (0,1)}
        assert len(counts) == 1
        result.append(dict(layer=item["layer"],formats=p.projection.formats,
                           arenas=p.bytes,launches=counts.pop(),waits=1,status=p.status_roles(),
                           images=len(p.projection.IMAGES)+4))
    print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
