# SPDX-License-Identifier: Apache-2.0
import hashlib
import io
from itertools import combinations
from pathlib import Path
import struct
import sys
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
from k2rt_quality.accelerated import scan,MODES,review
from k2rt_quality.kernel import oracle,sha


def fixture(kernel,*,all_rows=False,inject=None):
    readers={}
    for mode,at in zip(MODES,(256,255,510,511),strict=True):
        start=256 if mode=="MASK" else 0
        rows=[bytes(12) for _ in range(512)]
        rows[at]=struct.pack("<fff",0.,0.,1.)
        if mode=="CAP64":
            rows[400]=struct.pack("<fff",-0.,0.,0.)
        raw=b"".join(rows[start:])
        readers[mode]=io.BytesIO(raw),hashlib.sha256(),start,sha(raw)
    if inject:
        inject(readers)
    pairs,detail=scan(readers,[0]*512,3,510,kernel,all_rows=all_rows)
    matrix=dict(chunk=510,plan="a"*64,pairs=pairs,historical_identity=False,
                complete_corpus=False,price=None,deploy=False)
    review(matrix,matrix["plan"],"m",510)
    return pairs,detail


def slow(streams,n,label):
    return [oracle(x,y,label) for x,y in combinations(streams,2)]


class Fast(unittest.TestCase):
    def test_independent_sampling(self):
        pairs,d=fixture(slow)
        self.assertEqual(d["ALL_CAP64"]["first_word"],[255,2])
        self.assertEqual(d["ALL_CAP64"]["first_scored"],[400,0])
        self.assertIsNone(d["ALL_CAP64"]["first_scored_top1"])
        self.assertEqual(d["ALL_CAP64"]["mean_tv"],0.)
        self.assertEqual(d["MASK_SPLIT"]["first_scored_top1"],[256,2,0])
        self.assertEqual(pairs["MASK_ALL"]["standard"]["top1_agree"],254)
        for r in d.values():
            self.assertTrue({256,353,400,413,459,510}<=set(r["python_positions"]))

    def test_damaged_stream(self):
        def poison(rs):
            rs["ALL"][0].write(bytes(512*12+1))
            rs["ALL"][0].seek(0)
        with self.assertRaises(ValueError):
            fixture(slow,inject=poison)

    def test_bad_kernel(self):
        def bad(rows,n,label):
            data=slow(rows,n,label)
            if label>=0:
                data[0]["tv"]=.125
            return data
        with self.assertRaisesRegex(ValueError,"tv"):
            fixture(bad)


if __name__=="__main__":
    unittest.main()
