# SPDX-License-Identifier: Apache-2.0
import math
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(HERE),str(HERE.parent)]
from k2rt_quality.gate import assess, cases, greedy, screened_registry, wiki
from compiler.portfolio import Limits, Op, Offer, View, digest


def trial(ns, approved, change=None):
    key = digest(["proposal",ns])
    view = View("row","local")
    ops = (Op("gemm",(1,128),"f32",digest("op")),)
    o = Offer(str(ns),ops,view,view,"kl1",frozenset(),"exact",(1,),(ns,),digest("proof"))
    oid = digest(o)
    rows = {}
    for case in cases("model"):
        rows[case] = dict(key=key,offer=oid,case=case,level="model",
                          artifact=digest([key,case]),order=digest("order"),
                          observed_order=digest("order"),reference=digest("result"),
                          observed=digest("result"),total=9,planned=9,finite=True,
                          synchronized=True,closed=True,failures=0)
    if change:
        change(rows)
    approved[key,oid,"model"] = {k:digest(v) for k,v in rows.items()}
    return key,o,lambda:ns,rows


class Quality(unittest.TestCase):
    def test_registry(self):
        index={}
        slow=trial(20,index)
        fast=trial(1,index,lambda r:r["rollback"].update(observed=digest("stale")))
        reg,reports=screened_registry([fast,slow],"model",index)
        self.assertEqual(reports[0]["reasons"],["rollback different output"])
        o=slow[1]
        plan=reg.choose(o.ops,o.source,o.target,Limits("kl1",frozenset(),frozenset({"exact"}),(1,)))
        self.assertEqual(plan.invoke(),(20,))

    def test_veto(self):
        for mutate in (lambda r:r.pop("async_repeat"),lambda r:r["wiki"].update(total=8),
                       lambda r:r["tasks"].update(failures=1),
                       lambda r:r["greedy"].update(closed=1),
                       lambda r:r["words"].update(observed_order=digest("FMA")),
                       lambda r:r["words"].update(finite=False)):
            idx={}
            k,o,_,rows=trial(3,idx,mutate)
            self.assertFalse(assess(k,o,"model",idx,rows)["eligible"])
        idx={}
        k,o,_,rows=trial(4,idx)
        rows["wiki"]["artifact"]=digest("other")
        self.assertFalse(assess(k,o,"model",idx,rows)["eligible"])
        self.assertFalse(assess(k,o,"model",{},rows)["eligible"])

    def test_wiki(self):
        rows=[(0,i,math.log(2),math.log(3),float(i==400),i!=400) for i in range(256,511)]
        result=wiki(rows,1)
        self.assertEqual(result["worst"],(1,0,400,401))
        self.assertEqual(result["top1_equal"],254)
        self.assertAlmostEqual(result["candidate_ppl"],3)
        for bad in (rows[:-1],rows+[()],rows[::-1],[(0,256,0,0,math.nan,True)]+rows[1:]):
            with self.assertRaises(ValueError):
                wiki(bad,1)

    def test_generation(self):
        self.assertEqual(greedy([1,2],[1,3,4],5,{2},3)["first_difference"],1)
        self.assertEqual(greedy([1,2],[1,2],5,{2},3)["content_tokens"],1)
        for bad in ([2,1],[1],[True,2],[5,2]):
            with self.assertRaises(ValueError):
                greedy([1,2],bad,5,{2},3)


if __name__=="__main__":
    unittest.main()
