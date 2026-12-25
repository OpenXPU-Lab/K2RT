# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path
import tempfile
import struct
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
from k2rt_quality import generation as g


def run(ys,change=None):
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        def save(name,data):
            (root/name).write_bytes(data)
            return g.sha(data)
        p=dict(schema="natural.v1",prefix=254,capacity=256,limit=3,eog=[2],format="raw",
               prompt=g.sha(b"prompt"),tokenizer=g.sha(b"vocab"),vocab=3,
               policy="greedy-lowest-id",reference=g.sha(b"cpu"),candidate=g.sha(b"device"))
        pin=save("natural.json",g.canon(p).encode())
        receipts={}
        for arm,rows in zip(g.ARMS,([(1,1,0),(1,2,0),(0,0,1)],ys)):
            out=save(arm+".f32",b"".join(struct.pack("<fff",*r) for r in rows))
            ids=[r.index(max(r)) for r in rows]
            steps=[[i,253+i,ids[i-1] if i else None,t] for i,t in enumerate(ids)]
            receipts[arm]=dict(plan=pin,actual=p[arm],closed=True,teacher=False,
                               scores=out,steps=steps,stop="eog" if ids[-1]==2 else "limit")
        if change:
            change(receipts["candidate"])
        return g.replay(root,pin,save("generation.json",g.canon(receipts).encode()))


class Greedy(unittest.TestCase):
    def test_common(self):
        self.assertTrue(run([(1,1,0),(1,2,0),(0,0,1)])["exact_scores"])
        r=run([(2,1,0),(1,2,0),(0,0,1)])
        self.assertTrue(r["exact"])
        self.assertFalse(r["exact_scores"])
        r=run([(1,1,0),(0,0,1)])
        self.assertEqual((r["first_difference"],r["compared"],r["content_tokens"]),(1,2,1))
        r=run([(0,1,0),(1,2,0),(0,0,1)])
        self.assertEqual(r["compared"],1)

    def test_invalid(self):
        for mutate in (lambda r:r.update(teacher=True),lambda r:r.update(closed=1),
                       lambda r:r["steps"][1].__setitem__(2,1),
                       lambda r:r["steps"][0].__setitem__(3,1),
                       lambda r:r.update(stop="limit"),lambda r:r.update(scores=g.sha(b"bad"))):
            with self.assertRaises(ValueError):
                run([(1,1,0),(0,0,1)],mutate)
        for ys in ([(0,1,0)],[(0,0,1),(1,1,0)],[(0,0,float("inf"))]):
            with self.assertRaises(ValueError):
                run(ys)


if __name__=="__main__":
    unittest.main()
