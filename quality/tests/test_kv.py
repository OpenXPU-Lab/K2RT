# SPDX-License-Identifier: Apache-2.0
import itertools
from pathlib import Path
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
from k2rt_quality import kv as s

def fixture(p=250,mode=s.LAST,dirty=1,layers=42):
    plan=dict(prefix=p,selection=mode,dirty=dirty,layers=layers,
              reference=s.sha(b"ref"),candidate=s.sha(b"test"),contract=s.sha(b"contract"))
    records=[]
    for m in s.walk(p,mode,dirty,layers):
        n=m.get("download",0)//8192
        rows=[]
        for j in range(n):
            at=m["pos"]+m["width"]-n+j
            h=str((at,m["stage"]=="dirty")).encode()
            rows.append(dict(position=at,finite=True,hidden=s.sha(b"y"+h),scores=s.sha(b"z"+h)))
        records.append(dict(meta=m,rows=rows))
    return plan,records


class Stack(unittest.TestCase):
    def test_shapes(self):
        for p,m,d,n in itertools.product((1,17,63,64,65,128,244,245,250),range(3),range(2),(22,42)):
            plan,records=fixture(p,m,d,n)
            passes=2+2*d
            batches=(p+63)//64+6*passes
            self.assertEqual(records[-1]["meta"]["revision"],1+(n+2)*batches+passes-1)
            self.assertEqual(len(s.inspect(plan,records)),(p,1,0)[m]+6*passes)
            self.assertEqual(max(r["meta"].get("pos",0) for r in records),p+5)
            self.assertEqual(max(r["meta"].get("source",0) for r in records),p+5+6*d)
        with self.assertRaises(ValueError):
            fixture(251)

    def test_reject(self):
        for mutate in (lambda a:a.append(a[-1]),lambda a:a.pop(),
                       lambda a:a[0]["meta"].update(committed=1),
                       lambda a:a[0]["meta"].update(delivered=False),
                       lambda a:a[0]["rows"].append({}),
                       lambda a:a[3]["meta"].update(head_ok=False),
                       lambda a:a[10]["meta"].update(keep=249),
                       lambda a:a[-1]["rows"][0].update(scores=s.sha(b"old")),
                       lambda a:a[-1]["rows"][0].update(finite=False),
                       lambda a:a[-1]["meta"].update(ready=False)):
            p,a=fixture()
            mutate(a)
            with self.assertRaises(ValueError):
                s.inspect(p,a)

    def test_physical(self):
        empty=bytes(256*512)
        for at,m in ((0,1),(0,129),(239,17),(255,1)):
            prev=dict(k=empty,v=b"\x01"*len(empty))
            update=dict(k=b"\x02"*512*m,v=b"\x03"*512*m)
            after={k:v[:at*512]+update[k]+v[(at+m)*512:] for k,v in prev.items()}
            def run(before=s.TABLE,tail=s.TABLE,actual=after,status=(0,0)):
                return s.physical(before,tail,at,m,prev,update,actual,status)
            self.assertEqual(run()["k"],s.sha(after["k"]))
            bad=s.TABLE[:-1]+b"\x01"
            for kwargs in (dict(before=bad),dict(tail=bad),dict(status=(0,1)),
                           dict(actual=prev),dict(actual=dict(after,v=after["v"][:-1]+b"\x0a"))):
                with self.assertRaises(ValueError):
                    run(**kwargs)

    def test_cli_data(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            def save(name,obj):
                data=s.canon(obj).encode()
                (root/name).write_bytes(data)
                return s.sha(data)
            p,a=fixture()
            pin=save("stack-plan.json",p)
            r={k:dict(plan=pin,actual=p[k],events=a,closed=True) for k in ("reference","candidate")}
            receipt=save("stack-receipt.json",r)
            self.assertEqual(s.replay(root,pin,receipt)["returned_rows"],25)
            p,b=fixture()
            b[3]["rows"][0]["hidden"]=s.sha(b"error")
            with self.assertRaisesRegex(ValueError,"Y mismatch"):
                s.compare(p,a,b)


if __name__=="__main__":
    unittest.main()
