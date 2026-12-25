# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import struct
import sys
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from k2rt_quality import collection, positions, wikitext as w
from k2rt_quality.integrity import sha
from k2rt_quality.metrics import compare, row
from test_candidate import fixture

FIRST="77028668d4100ae14887efb98b22275485a6697374010631993f18d7d9693105"
CONTRACT="b5016ebdf122eea0af2cd55bef690d565d0629c8dce26ccf639d1caf51d6819d"


class WikiText(unittest.TestCase):
    def test_geometry(self):
        for tag,n,tail,targets in (("m",559,375,142545),("t",660,374,168300),("l",655,327,167025)):
            g=w.geometry(tag)
            self.assertEqual((g["blocks"],g["tail"],g["targets"]),(n,tail,targets))
            r=fixture(tag)
            self.assertEqual(w.check_summary(tag,r,r["contract_sha256"])["covered"],targets)

    def test_locked_partial(self):
        d=positions.read_json(HERE/"mini-first.json",FIRST)
        r=w.check_summary("m",d,CONTRACT)
        self.assertEqual((r["covered"],r["expected"],r["comparison"]),(255,142545,"f16_to_q4"))
        self.assertIsNone(r["metrics"])
        self.assertFalse(r["complete"])
        self.assertFalse(r["raw_rechecked"])
        for mutation in (lambda x:x.update(complete=True),
                         lambda x:x["shards"][0]["extremes"]["kl"].update(value=30.),
                         lambda x:x["contract"]["arms"]["candidate"].update(executable="d"*64)):
            bad=deepcopy(d)
            mutation(bad)
            key=bad["contract_sha256"]=sha(collection.encoded(bad["contract"]))
            with self.assertRaises(ValueError):
                w.check_summary("m",bad,key)

    def test_tail_and_corpus(self):
        with TemporaryDirectory() as tmp:
            c,s=Path(tmp)/"raw",Path(tmp)/"seq"
            raw=b"raw test\n"
            seq=bytes(512*4)+struct.pack("<i",2)
            c.write_bytes(raw)
            s.write_bytes(seq)
            with patch.dict(w.MODELS,m=("fixture","1"*64,sha(seq),513,3,0)),\
                    patch.dict(w.MINI,corpus=sha(raw)),patch.object(w,"CORPUS_BYTES",len(raw)):
                self.assertEqual(w.verify_corpus("m",c,s)["targets"],255)
                s.write_bytes(seq[:-4])
                with self.assertRaises(ValueError):
                    w.verify_corpus("m",c,s)
                s.write_bytes(seq)
                c.write_bytes(raw[:-1])
                with self.assertRaises(ValueError):
                    w.verify_corpus("m",c,s)

    def test_tiny_kl_and_tie(self):
        t=2.**-55
        result=compare([0.,0.],[0.,t],0)
        self.assertFalse(result["top1_equal"])
        self.assertAlmostEqual(result["kl"]/(t*t/8),1.)
        for v in (float("inf"),float("nan")):
            with self.assertRaises(ValueError):
                row(struct.pack("<f",v))
