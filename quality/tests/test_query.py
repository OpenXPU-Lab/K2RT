# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
from k2rt_quality import query as q


def fixture(width=17,start=0):
    p = dict(layers=1,start=start,width=width,capacity=256,heads=16,kv_heads=2,
             dim=128,generation=7)
    for k in q.CONTROL+q.ARMS:
        p[k]=q.sha(k.encode())
    return p


def rows(p):
    for pos in range(p["start"],p["start"]+p["width"]):
        for head in range(16):
            yield dict(coord=[0,pos,head,head//8,0,pos+1,7],finite=True,ready=True,
                       values={k:q.sha(k.encode()) for k in q.FIELDS})


class Query(unittest.TestCase):
    def test_denominator(self):
        p=fixture()
        b=list(rows(p))
        b[40]["values"]["denominators"]=q.sha(b"split")
        r=q.compare(p,rows(p),b)
        self.assertEqual(r["rows"],272)
        self.assertTrue(r["first_observed"]["same_inputs"])
        self.assertEqual(r["first_observed"]["location"],[0,2,8])
        self.assertFalse(r["exact"])
        b[40]["values"]["v_visible"]=q.sha(b"old")
        self.assertFalse(q.compare(p,rows(p),b)["first_observed"]["same_inputs"])

    def test_negative(self):
        p=fixture(2,254)
        for mutate in (lambda b:b.pop(),lambda b:b.append(b[-1]),lambda b:b.reverse(),
                       lambda b:b[0]["coord"].__setitem__(5,256),
                       lambda b:b[0]["coord"].__setitem__(6,6),
                       lambda b:b[8]["coord"].__setitem__(3,0),
                       lambda b:b[0].update(ready=1),lambda b:b[0].update(finite=False),
                       lambda b:b[0]["values"].pop("mask")):
            b=list(rows(p))
            mutate(b)
            with self.assertRaises(ValueError):
                q.compare(p,rows(p),b)

    def test_private_reader(self):
        p=fixture(1)
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            def write(name,raw):
                (folder/name).write_bytes(raw)
                return q.sha(raw)
            plan=write("query-plan.json",q.canon(p).encode())
            r={}
            for arm in q.ARMS:
                payload=write(arm+".jsonl",b"".join(q.canon(x).encode()+b"\n" for x in rows(p)))
                r[arm]=dict(plan=plan,arm=p[arm],closed=True,payload=payload)
            pin=write("query-receipt.json",q.canon(r).encode())
            self.assertTrue(q.replay(folder,plan,pin)["exact"])
            path=folder/"candidate.jsonl"
            path.write_bytes(path.read_bytes().rstrip())
            with self.assertRaisesRegex(ValueError,"stream digest"):
                q.replay(folder,plan,pin)


if __name__=="__main__":
    unittest.main()
