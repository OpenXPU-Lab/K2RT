# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
from k2rt_quality import order as o


def race():
    def node(i,deps,*accesses):
        return dict(id=i,after=deps,accesses=list(accesses))
    return dict(contract=o.sha(b"synthetic"),closed=True,resources={"K":256},completion=3,
                events=[node(0,[],["K",0,256,"W"]),node(1,[0],["K",0,256,"R"]),
                        node(2,[0],["K",0,128,"W"]),node(3,[1,2])])


class Order(unittest.TestCase):
    def test_stage(self):
        t=race()
        self.assertEqual(o.audit(t)["first"],dict(earlier=1,later=2,resource="K",
                                                  offset=0,length=128,operations=["R","W"]))
        t["events"][2]["after"]=[1]
        self.assertEqual(o.audit(t)["conflicts"],0)
        t["events"][2]["after"]=[0]
        t["events"][1]["accesses"]=[["K",128,128,"R"]]
        self.assertEqual(o.audit(t)["conflicts"],0)

    def test_alias(self):
        t=race()
        t["events"][2]["accesses"]=[["K",255,1,"R"]]
        self.assertEqual(o.audit(t)["conflicts"],0)
        t["events"][1]["accesses"]=[["K",128,128,"RW"]]
        self.assertEqual(o.audit(t)["first"]["length"],1)
        t["events"][2]["accesses"]=[["K",255,1,"W"]]
        self.assertEqual(o.audit(t)["conflicts"],1)

    def test_invalid(self):
        for mutate in (lambda e:e[3].update(after=[1]),lambda e:e[2].update(after=[3]),
                       lambda e:e[2].update(after=[True]),lambda e:e[0].update(id=False),
                       lambda e:e[2].update(accesses=[["K",128,129,"W"]]),
                       lambda e:e[2].update(accesses=[["K",0,0,"R"]])):
            t=race()
            mutate(t["events"])
            with self.assertRaises(ValueError):
                o.audit(t)

if __name__=="__main__":
    unittest.main()
