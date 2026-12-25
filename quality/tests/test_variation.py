# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
from test_accelerated import fixture,slow
from k2rt_quality.variation import reduce_private,canon


class TV(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pairs,private=fixture(slow)
        cls.obj=dict(matrix=dict(pairs=pairs,plan="a"*64,chunk=510,complete_corpus=False,
                     historical_identity=False,price=None,deploy=False),private=private,kernel="f"*64)

    def test_report(self):
        r=reduce_private(self.obj,"a"*64,"m",510,"f"*64)
        self.assertNotIn("first_word",canon(r))
        self.assertNotIn("private",canon(r))
        self.assertEqual(r["pairs"]["ALL_CAP64"]["first_scored"],400)
        self.assertEqual(r["pairs"]["ALL_CAP64"]["max_tv"],0.)

    def test_reject(self):
        for change in (lambda a:a["tv"].pop(),lambda a:a["tv"].__setitem__(0,1.),
                       lambda a:a.update(max_tv_position=1),
                       lambda a:a.update(first_scored_top1=[400,0,2]),
                       lambda a:a["python_positions"].remove(400),
                       lambda a:a.update(changed_words=0)):
            d=deepcopy(self.obj)
            change(d["private"]["ALL_CAP64"])
            with self.assertRaises(ValueError):
                reduce_private(d,"a"*64,"m",510,"f"*64)


if __name__=="__main__":
    unittest.main()
