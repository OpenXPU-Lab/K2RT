# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from decimal import Decimal, localcontext
import math
import struct
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
from k2rt_quality import trace as a


def h(s):
    return a.sha(s.encode())


def fixture():
    p = dict(schema="line6.v1", run="synthetic", fixture=a.MINI.copy(),
             f16_model=h("model"), prefix=h("prefix"), tokenizer=h("tokenizer"),
             target=1, arms={}, taps=[[0,"q",400,0,2],[0,"pv",400,0,2],[0,"pv",400,1,2]])
    for arm, build, order in zip(a.ARMS, "aabcc", "12334"):
        p["arms"][arm] = dict(build=h(build), order=h(order), route=h(arm),
                              weights=p["f16_model"] if arm=="f16" else a.MINI["q4"])
    return p


def emit(root, p, changes=None, bad_sync=False):
    def save(name, data):
        (root/name).write_bytes(data)
        return a.sha(data)
    pin = save("plan.json", a.canon(p).encode())
    receipts = {}
    for i, k in enumerate(a.ARMS):
        data = bytearray(4*(a.MINI["vocab"]+6))
        struct.pack_into("<f", data, 0, float(min(i,2)))
        for off,v in (changes or {}).get(k, []):
            struct.pack_into("<f",data,off,v)
        receipts[k] = dict(plan=pin, actual=p["arms"][k], payload=save(k+".bin",data),
                           synchronized=not bad_sync, target=p["target"], prefix=p["prefix"])
    return root, pin, save("receipt.json",a.canon(receipts).encode())


class Audit(unittest.TestCase):
    def test_full_width(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            r = a.audit(*emit(root,fixture()))
            self.assertTrue(r["exact_observed"])
            e = r["edges"]
            self.assertAlmostEqual(sum(e[k]["signed_nll"] for k in a.EDGES),
                                   e["end_to_end"]["signed_nll"])
            self.assertFalse(r["deploy"])
            r = a.audit(*emit(root,fixture(),{"fused":[(-4,1.)]}))
            self.assertFalse(r["exact_observed"])
            f = r["edges"]["fusion"]["first_observed"]
            self.assertEqual((f["tap"],f["first_channel"]),([0,"pv",400,1,2],1))
            self.assertEqual(r["edges"]["fusion"]["kl"],0)
            r = a.audit(*emit(root,fixture(),{"device":[(4,-0.)]}))
            self.assertFalse(r["exact_observed"])

    def test_negative(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for args in ({"bad_sync":True},{"changes":{"f16":[(-4,math.nan)]}},
                         {"changes":{"cpu":[(0,math.inf)]}}):
                with self.assertRaises(ValueError):
                    a.audit(*emit(root,fixture(),**args))
            argv = emit(root,fixture())
            (root/"ordered.bin").write_bytes(b"")
            with self.assertRaises(ValueError):
                a.audit(*argv)
            with self.assertRaises(ValueError):
                a.audit(root,h("wrong"),argv[-1])
        with self.assertRaises(ValueError):
            a.unique([("x",1),("x",1)])

    def test_contract(self):
        for change in (lambda p:p["arms"].pop("ordered"),
                       lambda p:p["arms"]["device"].update(order=h("other")),
                       lambda p:p["arms"]["fused"].update(weights=h("other")),
                       lambda p:p["taps"].reverse(),
                       lambda p:p["taps"].append(p["taps"][-1]),
                       lambda p:p["fixture"].update(logit=401),
                       lambda p:p.update(target=True)):
            p=fixture()
            change(p)
            with self.assertRaises(ValueError):
                a.validate(p)

    def test_stability(self):
        r=a.compare([1000.,1000.],[-1000.,-1000.],1)
        self.assertEqual((r["kl"],r["signed_nll"],r["top1_equal"]),(0.,0.,True))
        self.assertAlmostEqual(a.compare([0.,0.],[0.,math.log(3)],1)["kl"],
                               math.log(4/3)/2)
        self.assertAlmostEqual(a.compare([1000.,-1000.],[-1000.,1000.],0)["kl"],2000.)
        self.assertAlmostEqual(a.compare([1e30,1e30],[0.,1.],1)["kl"],math.log(math.cosh(.5)))

    def test_small_nonzero(self):
        with localcontext() as ctx:
            ctx.prec=120
            for exponent in (5,20,26,34,60,100,140):
                d=Decimal(2)**(-exponent)
                # Uniform reference gives KL = log(cosh(d/2)).
                expected=float((((d/2).exp()+(-d/2).exp())/2).ln())
                got=a.compare([0.,0.],[0.,float(d)],1)
                self.assertGreater(got["kl"],0.)
                self.assertTrue(math.isclose(got["kl"],expected,rel_tol=1e-13))
                self.assertLess(got["signed_nll"],0.)


if __name__ == "__main__":
    unittest.main()
