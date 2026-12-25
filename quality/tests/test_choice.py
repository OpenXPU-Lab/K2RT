# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
from k2rt_quality import choice as c


def h(x):
    return c.sha(str(x).encode())


def fixture(rule="sum"):
    p=dict(schema="choice.v1",dataset=h("v"),split=h("test"),format="raw",tokenizer=h("vocab"),
           protocol=h("zero-shot"),rule=rule,tie="lowest_index",items=[],
           reference=h("cpu"),candidate=h("device"))
    for i in range(3):
        options=[dict(continuation=h(i*2+j),tokens=j+1,characters=2*j+1) for j in range(2)]
        p["items"].append(dict(id=h(i),subject=h(i//2),prompt=h(i+10),options=options,answer=0))
    pin=h(c.canon(p))
    results={}
    for k in c.ARMS:
        rows=[]
        for i,item in enumerate(p["items"]):
            a=1. if i==(k=="candidate") else 2.
            choices=[dict(continuation=o["continuation"],nll=v)
                     for o,v in zip(item["options"],([a],[.5,1.]))]
            rows.append(dict(item=h(c.canon(item)),options=choices))
        results[k]=dict(actual=p[k],plan=pin,closed=True,items=rows)
    return p,results,pin


class Choice(unittest.TestCase):
    def test_offsetting(self):
        p,r,pin=fixture()
        result=c.score(p,r,pin)
        self.assertEqual(result["micro"]["regressed"],1)
        self.assertEqual(result["micro"]["improved"],1)
        self.assertEqual(result["micro"]["accuracy"]["candidate"],1/3)
        self.assertEqual(result["macro"]["reference"],.25)
        self.assertEqual(result["regression_indices"],[0])
        self.assertEqual(result["changed_indices"],[0,1])
        for rule in ("tokens","characters"):
            self.assertEqual(c.score(*fixture(rule))["micro"]["correct"]["reference"],0)

    def test_bad_receipts(self):
        for f in (lambda a:a.pop(),lambda a:a.reverse(),lambda a:a[0]["options"].reverse(),
                  lambda a:a[0]["options"][1]["nll"].pop(),
                  lambda a:a[0]["options"][0].update(nll=[float("inf")]),
                  lambda a:a[0]["options"][0].update(nll=[-1])):
            p,r,pin=fixture()
            f(r["candidate"]["items"])
            with self.assertRaises(ValueError):
                c.score(p,r,pin)

    def test_files(self):
        p,r,pin=fixture()
        r["candidate"]["items"][0]["options"][0]["nll"]=[1.5]
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            (folder/"choices.json").write_bytes(c.canon(p).encode())
            data=c.canon(r).encode()
            (folder/"results.json").write_bytes(data)
            self.assertEqual(c.replay(folder,pin,c.sha(data))["micro"]["ties"]["candidate"],1)
            with self.assertRaises(ValueError):
                c.replay(folder,h("wrong"),c.sha(data))


if __name__=="__main__":
    unittest.main()
