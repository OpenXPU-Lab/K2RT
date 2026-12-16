# SPDX-License-Identifier: Apache-2.0
"""Host mock with the actual Native17 graph prepare/replay serialization."""
import ctypes as c
from functools import lru_cache
import json
from pathlib import Path
import struct
import sys
from threading import Thread, get_ident
from types import SimpleNamespace
import unittest

from compiler.v04.commands import BUFFER, Launch, U32, View, Wait
from runtime.native import GRAPH_LAUNCH, GRAPH_WAIT, NativeError, Report, U64
from runtime.native17 import GraphCommand17, Native17
import gdn_middle
import plan

from gdn_txn import GDNExecutor, GDNTransactionError, LayerBinding, ResidentIO

GEOMETRY = Path(sys.argv.pop(1))
ROWS = json.loads(GEOMETRY.read_bytes())["layers"]
assert len(ROWS) == 30


@lru_cache()
def zero(size):
    return bytes(size)


class Owner:
    def __init__(self, rows, *, cross_domain=False, layout_fault=None, compact=False):
        self.native = n = object.__new__(Native17)
        n.session = c.c_void_p(101)
        n.owner_thread = get_ident()
        n.replay, n.overlap = True, False
        n.extents, n.buffers, n.kernels = {}, {}, {}
        n.graphs, n.launches, n._graph_sequence_ids, n._graph_schedules = {}, {}, {}, {}
        n.execution_calls = 0
        n.upload, n.download, n.report = self.upload, self.download, self.report
        n.functions = {"graph_prepare": self.prepare, "graph_execute": self.execute}
        self.generation = 700
        self.retired, self.expected, self.graphs, self.executed = [], [], {}, []
        self.memory = {}
        self.fail = None
        self.counters = {key: 0 for key, _ in Report._fields_}
        self.counters.update(pd_mask=3,pinned_mask=3)
        self.layers = []
        self.contacts = []
        alloc = 1

        def reserve(pd, size):
            nonlocal alloc
            v = View(pd, alloc, 256, size)
            key = pd, alloc
            n.extents[key] = size + 512
            n.buffers[key] = alloc + 30
            alloc += 1
            return v

        import placement
        if compact:
            import out_plan, w13ew
            entries = []
            for row in rows:
                p = (out_plan.layer(row, gdn_middle, w13_out=w13ew)
                     if row["output"]["format"] == "Q4_K" else plan.layer(row, gdn_middle))
                entries.append((row["layer"], int(row["layer"] >= 22), p))
            self.layout = placement.placement(entries, (8064 << 20,)*2)
            pools = {pd: reserve(pd, size) for pd, size in enumerate(self.layout.required) if size}
            self.packed = placement.bind(entries, pools, n.extents)
        for index, row in enumerate(rows):
            if compact:
                layer = self.packed[index]
                pd, p, a = layer.pd, layer.plan, layer.arenas
            else:
                pd = index % 2 if cross_domain else 0
                p = plan.layer(row, gdn_middle)
                a = {k: reserve(pd, size) for k, size in p.bytes.items()}
            if not compact and index % 3:
                x, y = (reserve(pd,p.sizes[r]) for r in ("x","y"))
                resident = ResidentIO(x,y,self.verify if index % 3 == 2 else None)
            else:
                resident = None
            self.layers.append(LayerBinding(row["layer"],p,pd,a,resident))

            for parity in (0,1):
                views = p.views(a, parity)
                if resident:
                    views.update(x=resident.x,y=resident.y)
                ops = p.commands(views,n.extents,pd)
                for op in ops[:-1]:
                    k=op.kernel
                    rec=n.kernels.setdefault((pd,k.symbol),SimpleNamespace(
                        abi=(k.cluster_count,k.core_count,tuple(k.kinds)),handle=len(n.kernels)+100))
                    assert rec.abi==(k.cluster_count,k.core_count,tuple(k.kinds))
                self.expected.append((row["layer"],parity,ops,views,p.status_roles()))

        if layout_fault:
            layout_fault(self)

    def init(self):
        self.executor = GDNExecutor(self.native,self.layers,self.native.extents,generation=self.generation,
                                    current_generation=lambda: self.generation,
                                    retire=lambda generation,error: self.retired.append((generation,str(error))))
        return self.executor

    def report(self):
        return self.counters.copy()

    def upload(self,view,data):
        assert len(data)==view.size
        self.counters["h2d_bytes"]+=len(data)
        self.memory[view]=data

    def download(self,view):
        self.counters["d2h_bytes"]+=view.size
        return self.memory.get(view,zero(view.size))

    def prepare(self,session,records,count,out,fail):
        expected = self.expected[len(self.graphs)]
        _,_,ops,_,_=expected
        assert session==self.native.session and len(ops)==count
        assert c.sizeof(GraphCommand17)==600
        for row,op in zip(records,ops,strict=True):
            assert row.pd == op.owner
            if type(op) is Wait:
                assert row.kind==GRAPH_WAIT and row.arg_count==0
            else:
                assert isinstance(op,Launch) and row.kind==GRAPH_LAUNCH
                assert row.id==self.native.kernels[op.owner,op.kernel.symbol].handle
                assert row.arg_count==len(op.arguments)
                for kind,arg,actual in zip(op.kernel.kinds,op.arguments,row.args[:row.arg_count],strict=True):
                    expected_arg=(kind,self.native.location(arg)[1],arg.offset,arg.size) if kind==BUFFER else (U32,arg,0,0)
                    assert (actual.kind,actual.value,actual.offset,actual.bytes)==expected_arg
        handle = len(self.graphs)+10
        self.graphs[handle]=expected
        c.cast(out,c.POINTER(U64))[0]=handle
        c.cast(fail,c.POINTER(c.c_size_t))[0]=c.c_size_t(-1).value
        return 0

    def execute(self,session,handle,fail):
        assert session==self.native.session and handle in self.graphs
        layer,parity,ops,views,status=self.graphs[handle]
        self.executed.append((layer,parity))
        if self.fail=="native":
            c.cast(fail,c.POINTER(c.c_size_t))[0]=0
            return -17
        for role in status:
            view=views[role]
            assert self.memory.get(view)==zero(view.size), "stale status was not cleared"
            self.memory[view]=(b"\x01"+bytes(63))*(view.size//64)
        if self.fail=="status":
            self.memory[views[status[0]]]=b"\x01\x01"+self.memory[views[status[0]]][2:]
        for role in ("next_history","next_state","y"):
            view=views[role]
            self.memory[view]=zero(view.size)
            if self.fail==role:
                self.memory[view]=struct.pack("<I",0x7fc01234)+zero(view.size-4)
        self.counters["launches"]+=len(ops)-1
        self.counters["launch_attempts"]+=len(ops)-1
        self.counters["waits"]+=2 if self.fail=="counter" else 1
        if self.fail=="generation":
            self.generation+=1
        return 0

    def verify(self, request):
        assert (request.generation, request.parity)==(self.generation,self.executor.parity)
        assert (request.layer, request.parity)==self.executed[-1]
        if self.fail=="attestation":
            return False  # Must not be interpreted as an admitted byte count.
        _,_,_,views,_=self.expected[self.executed_index(request.layer,request.parity)]
        assert (request.history, request.state, request.y)==(views["next_history"],views["next_state"],views["y"])
        self.contacts.append(request)
        self.counters["d2h_bytes"]+=64
        return 64

    def executed_index(self,layer,parity):
        return next(i for i,e in enumerate(self.expected) if e[:2]==(layer,parity))

    def run(self, tx, row=None):
        return [tx.run(item.layer, host_x=zero(item.plan.sizes["x"]) if item.resident is None else None)
                for item in (self.layers if row is None else [self.layers[row]])]


class TransactionTests(unittest.TestCase):
    def test_compact_serial_graph(self):
        from compiler.v04.residency import serial_layout, Stage
        o = Owner(ROWS, compact=True)
        self.assertEqual(len(o.native.buffers), 2)
        layout = o.layout
        self.assertEqual(sum(layout.required), 1013602816 + 30*4390912 + sum(layout.scratch))
        for pd in range(2):
            layers = [b for b in o.layers if b.pd == pd]
            self.assertTrue(layers)
            self.assertEqual(len({b.arenas["scratch"].offset for b in layers}), 1)
            self.assertEqual(max(b.arenas["scratch"].size for b in layers), layout.scratch[pd])
        ex = o.init()
        for step in range(2):
            with ex.begin(700, step) as tx:
                self.assertEqual(len(o.run(tx)), 30)
                tx.commit()
        self.assertEqual((o.counters["launches"], o.counters["waits"]), (656,60))
        self.assertEqual(ex.parity, 0)
        self.assertEqual(o.retired, [])
        print("GDN pool bytes", layout.required, "scratch", layout.scratch)
        with self.assertRaises(ValueError):
            serial_layout(layout.stages, (layout.required[0]-1, layout.required[1]))
        with self.assertRaises(ValueError):
            serial_layout(layout.stages*2, layout.required)
        with self.assertRaises(ValueError):
            serial_layout([Stage(0, 0, 2**32, 1, 0)], (2**33,0))
        with self.assertRaises(ValueError):
            layout.bind({0: View(0,1,0,layout.required[0])}, o.native.extents)

    def test_30_layers_two_steps_and_host_resident(self):
        o=Owner(ROWS,cross_domain=True)
        ex=o.init()
        self.assertEqual(len(o.graphs),60)
        old=ex.state_views(o.layers[0].layer)
        for i in range(2):
            with ex.begin(700,i) as tx:
                results=o.run(tx)
                self.assertEqual(ex.parity,i)
                self.assertIsInstance(results[0],bytes)
                self.assertEqual(results[1],o.layers[1].resident.y)
                tx.commit()
            self.assertEqual(ex.next_step,i+1)
        self.assertEqual(old,ex.state_views(o.layers[0].layer))
        self.assertEqual(len(o.executed),60)
        self.assertEqual(len(o.contacts),20)
        self.assertEqual(o.counters["waits"],60)
        self.assertEqual(o.retired,[])

    def test_rollback_status_nan_replay_counter_and_stale_generation(self):
        for failure in ("native","status","next_history","next_state","y","counter","generation"):
            with self.subTest(failure=failure):
                o=Owner(ROWS[:2]); ex=o.init(); old=ex.state_views(o.layers[0].layer)
                with self.assertRaises((GDNTransactionError, NativeError)):
                    with ex.begin(700,0) as tx:
                        o.fail=failure
                        o.run(tx,row=0)
                self.assertEqual((ex.parity,ex.next_step,ex.state_views(o.layers[0].layer)),(0,0,old))
                self.assertTrue(ex.retired)
                self.assertEqual(len(o.retired),1)
                with self.assertRaises(GDNTransactionError):
                    ex.begin(700,0)

    def test_failed_later_layer_discards_whole_token(self):
        o=Owner(ROWS[:3]); ex=o.init()
        with self.assertRaisesRegex(GDNTransactionError,"attestation"):
            with ex.begin(700,0) as tx:
                o.run(tx,row=0)
                o.run(tx,row=1)
                o.fail="attestation"
                o.run(tx,row=2)
        self.assertEqual(ex.parity,0)
        self.assertEqual(len(o.executed),3)
        self.assertEqual(len(o.retired),1)

    def test_no_reentry_out_of_order_and_wrong_generation(self):
        o=Owner(ROWS[:2]); ex=o.init()
        with self.assertRaises(GDNTransactionError):
            ex.begin(699,0)
        self.assertFalse(ex.retired)
        with self.assertRaisesRegex(GDNTransactionError,"layer order"):
            with ex.begin(700,0) as tx:
                with self.assertRaisesRegex(GDNTransactionError,"reentry"):
                    ex.begin(700,0)
                threads=[]
                def foreign():
                    try:
                        o.run(tx,row=0)
                    except GDNTransactionError:
                        threads.append(True)
                t=Thread(target=foreign)
                t.start()
                t.join()
                self.assertEqual(threads,[True])
                o.run(tx,row=1)
        self.assertTrue(ex.retired)
        self.assertEqual(o.executed,[])

    def test_no_commit_and_allocation_rebind(self):
        for condition in ("abandon","rebind","incomplete"):
            o=Owner(ROWS[:2]); ex=o.init()
            if condition=="abandon":
                with self.assertRaisesRegex(GDNTransactionError,"not committed"):
                    with ex.begin(700,0) as tx:
                        o.run(tx,row=0)
            else:
                with self.assertRaises(GDNTransactionError):
                    with ex.begin(700,0) as tx:
                        if condition=="rebind":
                            v=o.layers[0].arenas["state"]
                            o.native.buffers[(v.owner,v.allocation)]+=100
                            o.run(tx,row=0)
                        else:
                            tx.commit()
            self.assertTrue(ex.retired)
            self.assertEqual(ex.parity,0)
            self.assertEqual(len(o.retired),1)

    def test_foreign_and_aliased_views_rejected_before_prepare(self):
        def foreign(owner):
            layer=owner.layers[0]
            old=layer.arenas["state"]
            layer.arenas["state"]=View(1,old.allocation,old.offset,old.size)
        def alias(owner):
            owner.layers[1].arenas["state"]=owner.layers[0].arenas["state"]
        for change in (foreign,alias):
            o=Owner(ROWS[:2],layout_fault=change)
            with self.assertRaises(ValueError):
                o.init()
            self.assertEqual(o.graphs,{})


if __name__=="__main__":
    unittest.main()
