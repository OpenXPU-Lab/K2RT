# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
from k2rt_quality import tasks as t


def example():
    h = "a"*64
    rows = []
    for name,case in t.cases().items():
        ids = case["ids"]["minicpm"]
        for arm in ("cpu","graph"):
            i = dict(case=name,arm=arm,family="minicpm",profile=arm,model_sha256=h,
                     input_sha256=ids["sha256"],engine_sha256=h,stack_sha256=h,
                     prompt_n=ids["count"],steps=3,ctx=512,batch=64)
            text = case["answers"][0]
            r = dict(identity=i,ids=[1,2,3],ids_before_or_at_eog=[1,2],
                     eog_position=1,eog_id=2,stdout_sha256=h,text=text,
                     normalized=t.normalize(name,text))
            r["pass"]=True
            rows.append(r)
    return dict(schema="main56-quality-result-v1",prompts_lock_sha256=t.LOCK,
                cpu_reference="cpu",decoder_sha256=h,results=rows)


class Tasks(unittest.TestCase):
    def test_unicode_delimiters(self):
        self.assertEqual(t.normalize("mixed-order"," A\uff0c B,c "), "a, b, c")
        self.assertEqual(t.normalize("mixed-order","e\u0301,X"), "\u00e9, x")

    def test_regrade(self):
        doc=example()
        self.assertEqual(t.regrade(doc,"graph",[2])["strict_correct"],9)
        doc["results"][1].update(ids=[5,2,3],ids_before_or_at_eog=[5,2],
                                 text="wrong",normalized="wrong",**{"pass":False})
        r=t.regrade(doc,"graph",[2])
        self.assertEqual(r["regressions"],["math"])
        self.assertFalse(r["exact"])

    def test_reject(self):
        for change in (lambda x:x.pop(), lambda x:x.append(x[0]),
                       lambda x:x[0].update(eog_position=2),
                       lambda x:x[1]["identity"].update(batch=17),
                       lambda x:x[1].update(text="wrong")):
            doc=example()
            change(doc["results"])
            with self.assertRaises(ValueError):
                t.regrade(doc,"graph",[2])


if __name__=="__main__":
    unittest.main()
