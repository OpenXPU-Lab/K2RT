# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from k2rt_quality.contracts import MODELS
from k2rt_quality.integrity import sha
from k2rt_quality.partition import standard, verify_inventory
from k2rt_quality.metrics import decimal_check
from k2rt_quality.kernel import oracle


def sample(p, mode, row):
    first = 0 if mode=="all" else p-1
    size = 23-first
    calls = [[0,p,first,p-first]]+[[i,1,0,i+1-first] for i in range(p,23)]
    request = ["cpu",512,64,64,p,mode,22,2048,32000,[0,0,1,0,0,0,0],[0,1,92,0,0,0,0]]
    hashes = [sha(str(i).encode()) if i!=16 else sha(row) for i in range(first,23)]
    return dict(input=sha(bytes(92)),model=MODELS["t"][1],hashes=hashes,
        sha256=sha("".join(hashes).encode()),
        receipt=dict(request=request,rows=size,closed=True,calls=calls),
        summary=dict(rows=size,bytes=128000*size,head="ggml-scheduled-q6_k",price=None,provider_verified=False))


class Selection(unittest.TestCase):
    def setUp(self):
        temp=TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.files=[Path(temp.name)/key for key in ("ids","a","b")]
        self.a=bytes(128000)
        self.b=struct.pack("<f",-1.)+self.a[4:]
        for path,raw in zip(self.files,(bytes(92),self.a,self.b),strict=True):
            path.write_bytes(raw)
        self.all=sample(17,"all",self.a)
        self.last=sample(17,"last",self.b)

    def test_one_row(self):
        d=standard(self.all,self.last)
        self.assertIsNone(d["metrics"])
        self.assertEqual((d["first_difference"],d["different_rows"],d["teacher_differences"]),(16,1,0))
        r=standard(self.all,self.last,self.files)["metrics"]
        self.assertEqual((r["words"],r["first"],r["tops"]),(1,0,(0,1)))
        self.assertGreater(r["signed_nll"],0)
        tokens=b"0 "*23+b"9"
        self.files[0].write_bytes(tokens)
        self.assertEqual(standard(self.all,self.last,self.files,text_ids_sha=sha(tokens))["metrics"],r)
        self.files[0].write_bytes(b"1 "+tokens)
        with self.assertRaisesRegex(ValueError,"do not match"):
            standard(self.all,self.last,self.files,text_ids_sha=sha(b"1 "+tokens))

    def test_stale_row_inventory(self):
        one=sample(16,"all",self.b)
        self.assertEqual(standard(self.all,one,self.files)["comparison"],"teacher_boundary")
        with self.assertRaisesRegex(ValueError,"mixed partition"):
            standard(self.last,one)
        one["hashes"]=self.all["hashes"]
        with self.assertRaisesRegex(ValueError,"table and row"):
            standard(self.all,one)
        one["sha256"]=self.all["sha256"]
        with self.assertRaisesRegex(ValueError,"digest"):
            standard(self.all,one,self.files)

    def test_binding(self):
        for change in (lambda d:d["receipt"]["calls"][0].__setitem__(2,0),
                       lambda d:d["receipt"].update(closed=1),
                       lambda d:d.update(input="a"*64),
                       lambda d:d["summary"].update(rows=23),
                       lambda d:d["hashes"].pop()):
            bad=sample(17,"last",self.b)
            change(bad)
            with self.assertRaises(ValueError):
                standard(self.all,bad)

    def test_inventory(self):
        table = self.b + self.a*6
        self.last.update(sha256=sha(table), hashes=[sha(self.b)]+[sha(self.a)]*6)
        self.assertEqual(verify_inventory(self.last,table),7)
        self.last["hashes"].reverse()
        with self.assertRaisesRegex(ValueError,"position 16"):
            verify_inventory(self.last,table)
        with self.assertRaisesRegex(ValueError,"table digest"):
            verify_inventory(self.last,self.a*7)
        with self.assertRaisesRegex(ValueError,"extent"):
            verify_inventory(self.last,table[:-1])

    def test_new_input_file(self):
        one=sample(16,"all",self.b)
        one["receipt"]["request"][-1][1]+=1
        with self.assertRaisesRegex(ValueError,"actual ID bytes"):
            standard(self.all,one)
        r=standard(self.all,one,self.files)
        self.assertFalse(r["same_input_stamp"])
        self.assertTrue(r["input_bytes_rechecked"])
        one["receipt"]["request"][-2][1]+=1
        with self.assertRaisesRegex(ValueError,"different source"):
            standard(self.all,one,self.files)

    def test_decimal(self):
        a=bytes(8)
        b=struct.pack("<ff",0.,2.**-21)
        r=oracle(a,b,1)
        d=decimal_check(a,b,1,r)
        self.assertAlmostEqual(float(d["kl"])/(2.**-45),1.,places=12)
        self.assertGreater(float(d["reverse_kl"]),0.)
        self.assertLess(float(d["signed_nll"]),0.)
        self.assertEqual(float(decimal_check(a,a,1,oracle(a,a,1))["kl"]),0.)
        with self.assertRaisesRegex(ValueError,"decimal KL"):
            decimal_check(a,b,1,dict(r,kl=0.))
        with self.assertRaisesRegex(ValueError,"decimal target"):
            decimal_check(a,b,1,dict(r,signed_nll=0.))
        with self.assertRaisesRegex(ValueError,"missing row"):
            standard(self.all,self.last,decimal=True)
