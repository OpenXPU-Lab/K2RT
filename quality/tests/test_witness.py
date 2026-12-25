# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from copy import deepcopy
import sys
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
import test_matrix as m
from k2rt_quality.witness import review,aggregate,point


class Witness(unittest.TestCase):
    def test_float_envelopes(self):
        import random
        from k2rt_quality.metrics import compare
        import struct
        def unpacked(xs):
            fmt="<%df"%len(xs)
            return struct.unpack(fmt,struct.pack(fmt,*xs))
        rng=random.Random(75)
        for j in range(600):
            v=(3,32,511)[j%3]
            m=(1e-32,.01,1.,10.,1e5,1e35)[j%6]
            x=unpacked([rng.uniform(-m,m) for i in range(v)])
            y=unpacked([t+rng.uniform(-m,m)*(1 if j%5 else 1e-6) for t in x])
            t=j%v
            r=compare(x,y,t)
            point(dict(r,hits=[z.index(max(z))==t for z in (x,y)],position=400,
                       global_target=401,exact=x==y),0,400,v)

    @classmethod
    def setUpClass(cls):
        cls.data=m.Matrix().trial()

    def test_replay(self):
        d=self.data
        v=review(d,d["plan"],"m",0)
        self.assertFalse(v["raw_verified"])
        self.assertEqual(v["pairs"]["MASK_ALL"]["changed_scored"],1)
        self.assertEqual(v["pairs"]["ALL_CAP64"]["changed_scored"],0)
        for key,c in ((d["plan"],1),("9"*64,0)):
            with self.assertRaises(ValueError):
                review(d,key,"m",c)

    def test_reject(self):
        for edit in (lambda a:a.update(first=400),lambda a:a.update(changed=0),
                     lambda a:a["standard"].update(mean_kl=3.),
                     lambda a:a["points"][2].update(position=259),
                     lambda a:a["points"][0].update(exact=True),
                     lambda a:a["points"][0].update(signed_nll=0.),
                     lambda a:a["points"][0].update(hits=[True,True])):
            d=deepcopy(self.data)
            edit(d["pairs"]["MASK_ALL"])
            with self.assertRaises(ValueError):
                review(d,d["plan"],"m",0)

    def test_resealed_contradiction(self):
        d=deepcopy(self.data)
        p=d["pairs"]["ALL_CAP64"]
        p["points"][23].update(reference_nll=1.,candidate_nll=1.)
        p["standard"]=aggregate(p["points"])
        point(p["points"][23],0,279,130560)
        with self.assertRaisesRegex(ValueError,"shared arm conflict"):
            review(d,d["plan"],"m",0)


if __name__=="__main__":
    unittest.main()
