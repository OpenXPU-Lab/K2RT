# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import struct
import sys
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
from k2rt_quality import invariance as inv


def data(start=0,n=2,widths=(1,2)):
    return dict(contract=inv.sha(b"uniform scores"),start=start,rows=n,capacity=start+n+1,
                widths=list(widths),repeats=2)


def fixture(p,bug=False):
    # Q and K are zero. All visible V are one; a future poison is FP16 max.
    for w,role,r in inv.variants(p):
        batches=[]
        stop=p["start"]+p["rows"]
        for i in range(p["start"],stop,w):
            batch=[]
            last=min(i+w,stop)
            for j in range(i,last):
                leaked=bug and role=="old_suffix" and r==1 and j+1<last
                y=(j+1+65504.)/(j+2) if leaked else 1.
                batch.append(dict(position=j,visible=inv.sha(str(j).encode()),
                                  output=inv.sha(struct.pack("<f",y)),finite=True,ready=True))
            batches.append(batch)
        yield dict(id=inv.sha(str((w,role,r)).encode()),width=w,role=role,repeat=r,
                   contract=p["contract"],closed=True,batches=batches)


class Invariance(unittest.TestCase):
    def test_boundary(self):
        for end in (64,256,512,513,1024,4096,16384):
            p=data(end-2)
            result=inv.check(p,fixture(p,True))
            self.assertEqual(result["first"],dict(width=2,role="old_suffix",repeat=1,position=end-2))
            self.assertEqual(result["differences"],1)

    def test_widths(self):
        p=data(383,130,(1,2,8,16,17,63,64,65,128,129))
        result=inv.check(p,fixture(p))
        self.assertEqual((result["runs"],result["comparisons"],result["differences"]),(80,10270,0))

    def test_missing(self):
        for change in (lambda r:r.pop(),lambda r:r.reverse(),
                       lambda r:r[0]["batches"][0].pop(),
                       lambda r:r[1]["batches"][0][0].update(visible=inv.sha(b"drift")),
                       lambda r:r[1].update(id=r[0]["id"])):
            p=data()
            records=list(fixture(p))
            change(records)
            with self.assertRaises(ValueError):
                inv.check(p,records)


if __name__=="__main__":
    unittest.main()
