# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
import struct
from tempfile import TemporaryDirectory
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
from k2rt_quality.feedback import compact_rows,history,reconcile,sha


def example(n=2):
    a=[((0,63,-1),("h","s",0)),((1,64,0),("x","y",2))][:n]
    p=dict(limit=n,eog=[2],prefix=64,vocab=3)
    r=dict(decisions=n,heads=3*n-1,different_rows=0,closed=True)
    d=dict(decisions=n,content=1,decode_rows=n-1,exact=True,price=None,hardware_verified=False,
           agreement={k:dict(rows=n if k=="teacher" else n-1,hidden=0,scores=0,choices=0,first=None)
                      for k in (["teacher","replay","replay_vs_teacher"] if n>1 else ["teacher"])})
    return a,a+a[1:],p,r,d


class Feedback(unittest.TestCase):
    def test_history(self):
        events=list(history(17,7,42))
        self.assertEqual((len(events),events[-1][4]),(22,883))
        self.assertEqual([e for e in events if e[0]==5],[[5,1,0,310],[5,2,17,619]])
        single=list(history(65,1,22))
        self.assertEqual([e[0] for e in single],[0,0,5,1,1])
        self.assertEqual([e[3] for e in single if e[0]!=5],[2,1,2,1])

    def test_retained_order(self):
        with TemporaryDirectory() as d:
            folder=Path(d)
            pins={}
            p=dict(prefix=17,vocab=3,limit=3,eog=[2])
            steps=[(0,16,-1,1),(1,17,1,1),(2,18,1,2)]
            for prefix,series in (("",steps),("fixed_",steps+steps[1:])):
                records=b"".join(struct.pack("<4i",*s) for s in series)
                logits=b"".join(struct.pack("<3f",*(i==s[3] for i in range(3))) for s in series)
                for name,raw in (("steps.i32",records),("hidden.f32",bytes(8192*len(series))),
                                 ("scores.f32",logits)):
                    (folder/(prefix+name)).write_bytes(raw)
                    pins[prefix+name.split(".")[0]]=sha(raw)
            a,b,w=compact_rows(folder,pins,p,3)
            self.assertEqual([t[-1] for t in w["natural"]],[1,1,2])
            self.assertEqual(w["changes"],{})
            for f in folder.glob("*.f32"):
                f.rename(f.with_suffix(".away"))
            self.assertEqual(compact_rows(folder,pins,p,3,w),(a,b,w))
            w["changes"]["0"]=w["natural"][0]
            with self.assertRaises(ValueError):
                compact_rows(folder,pins,p,3,w)
            w["changes"].clear()
            w["natural"].reverse()
            with self.assertRaises(ValueError):
                compact_rows(folder,pins,p,3,w)

    def test_success(self):
        self.assertFalse(reconcile(*example(1),0)["decode_reuse_observed"])
        self.assertTrue(reconcile(*example(),0)["exact"])

    def test_difference(self):
        a,b,p,r,d=example()
        r["different_rows"]=1
        d["exact"]=False
        b[1]=(b[1][0],("x","z",1))
        for k in ("teacher","replay_vs_teacher"):
            d["agreement"][k].update(scores=1,choices=1,first=dict(index=1,stream="scores",word=1,
                                                                  point="first_decode"))
        verdict=reconcile(a,b,p,r,d,4)
        self.assertFalse(verdict["exact"])
        self.assertNotIn("word",verdict["agreement"]["teacher"]["first"])
        with self.assertRaises(ValueError):
            reconcile(a,b,p,r,d,0)

    def test_invalid(self):
        for bad in (lambda b:b.pop(),lambda b:b.reverse(),
                    lambda b:b.__setitem__(2,((1,64,1),b[2][1]))):
            a,b,p,r,d=example()
            bad(b)
            with self.assertRaises(ValueError):
                reconcile(a,b,p,r,d,0)


if __name__=="__main__":
    unittest.main()
