# SPDX-License-Identifier: Apache-2.0
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
from unittest import TestCase

from compiler.portfolio import Limits, Op, View, Registry, Offer, digest
from examples.reuse13.dispatch16 import plan, counts, ORDER, select
from compiler.v04.stream16_coalesce import fanout
from compiler.v04.stream16 import lower_stream, product_spans
from compiler.v04.commands import View as Span

DOC = Path(__file__).resolve().parents[1] / "docs/research"


class Portfolio(TestCase):
    def setUp(self):
        self.a = View("packed", "local")
        self.b = View("row", "peer")
        self.lim = Limits("kl1", frozenset({"mac"}), frozenset({"strict"}), (64, 64))
        self.ops = tuple(Op(kind,(3,64),"f32",digest(kind)) for kind in ("gemm","relu"))
        self.base = Offer("both",self.ops,self.a,self.b,"kl1",frozenset({"mac"}),
                          "strict",(64,40),(15,16,17),digest("calibration"))

    def test_transfer_and_cold_setup(self):
        reg = Registry()
        boundary = tuple(digest(i) for i in range(3))
        for opt in (self.base, replace(self.base,recipe="left",ops=self.ops[:1],target=self.a,
                                       setup_ns=13,samples_ns=(2,)),
                    replace(self.base,recipe="right",ops=self.ops[1:],source=self.b,samples_ns=(2,)),
                    replace(self.base,recipe="dma",ops=(),samples_ns=(9,),boundary=boundary[1])):
            reg.register(opt, lambda o=opt: o.recipe)
        def choose(n, bounds):
            return reg.choose(self.ops,self.a,self.b,replace(self.lim,requests=n),boundaries=bounds)
        self.assertEqual(choose(1,boundary).invoke(), ("both",))
        self.assertEqual(choose(10,()).invoke(), ("both",))
        self.assertEqual(choose(10,boundary[::-1][:1]+(digest(99),boundary[0])).invoke(), ("both",))
        winning = choose(10,boundary)
        self.assertEqual(winning.invoke(), ("left","dma","right"))
        self.assertEqual(winning.score_ns,143)

    def test_multiple_allowed_contracts_cannot_be_spliced(self):
        reg = Registry()
        reg.register(replace(self.base, ops=self.ops[:1], target=self.a), lambda: 0)
        reg.register(replace(self.base, ops=self.ops[1:], contract="lossy"), lambda: 1)
        with self.assertRaises(ValueError):
            reg.choose(self.ops, self.a, self.b,
                       replace(self.lim, contracts=frozenset(("strict", "lossy"))))

    def test_fail_closed(self):
        for costs in ((True,), (0,), (), (float("nan"),)):
            with self.assertRaises(ValueError):
                replace(self.base,samples_ns=costs)
        reg = Registry()
        reg.register(self.base, lambda: self.fail("unexpected lowering"))
        for key, value in (("budget",(100,39)),("contracts",frozenset({"approx"})),
                           ("hardware","other"),("capabilities",frozenset())):
            with self.assertRaises(ValueError):
                reg.choose(self.ops,self.a,self.b,replace(self.lim,**{key:value}))
        with self.assertRaises(ValueError):
            reg.choose((replace(self.ops[0],shape=(1,64)),self.ops[1]),self.a,self.b,self.lim)

    def test_real_dispatch_selection(self):
        history = DOC/"dispatch16.json"
        fit = DOC/"dispatch16-fit.json"
        full = json.loads(fit.read_bytes())
        jobs, paths, eta, _ = plan(history)
        self.assertEqual(eta,full["report"]["estimated_ns"])
        selected = json.loads((DOC/"dispatch16-check.json").read_bytes())
        _, chosen, record, *_ = select(history,fit,selected["native"])
        self.assertEqual(selected["report"]["selection"],record)
        with self.assertRaises(ValueError):
            select(history,fit,"0"*64)
        for ledger, routes, order in ((full,paths,ORDER),(selected,chosen,("shared",)*12)):
            r = ledger["report"]
            self.assertEqual(counts(jobs,routes,order),ledger["queues"])
            self.assertEqual(digest(r["plans"]),digest(routes))
            self.assertEqual(tuple(a for a,*_ in r["runs"]),order)
            for arm in routes:
                self.assertEqual(median(v for a,v,*_ in r["runs"] if a==arm),r["median_ns"][arm])
            for arm, elapsed, launches, waits in r["runs"]:
                self.assertGreater(elapsed,0)
                self.assertEqual((launches,waits),(12 if arm=="shared" else 16,2))

    def test_alias_rejection(self):
        caps = {(0,0):4096}
        def pair(offset):
            shape = (128,32,16,0)
            src = Span(0,0,0,4096)
            sizes = product_spans(shape)
            args = []
            for i, n in enumerate(sizes):
                slot = offset+i
                caps[0,slot] = n
                args.append(Span(0,slot,0,n))
            codes,w,scale,status,y = args
            return lower_stream(0,src,codes,status,w,scale,y,shape,caps)
        a,b = pair(1),pair(6)
        graph, records = fanout((a,b),caps)
        self.assertEqual((len(graph),len(records)),(4,1))
        with self.assertRaises(ValueError):
            fanout((a,a),caps)
