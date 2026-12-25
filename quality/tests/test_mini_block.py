# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from k2rt_quality import mini as m, compact


class WikiBlock(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.seq,self.wit,self.tab = (root/x for x in ("seq","wit","tsv"))
        ids = root/"ids"
        ids.write_bytes(bytes(2048))
        raw = ids.read_bytes()+bytes([1])*(4*m.p.TOKENS-2048)
        self.seq.write_bytes(raw)
        shape = m.positions.Shape(m.p.TOKENS,m.p.VOCAB,0,m.sha(raw))
        self.tab.write_bytes(m.positions.HEADER+b"".join(
            f"0\t{i}\t{i+1}\t1\t1\t0\t1\t0\t0\n".encode() for i in range(256,511)))
        _,pin,f,q = m.positions.read_positions(self.tab,shape,0,1)
        piece = dict(first=0,blocks=1,q4_matches_history=True,positions_sha256=pin,
                     f16_nll_sequence_sha256=f,q4_nll_sequence_sha256=q)
        self.wit.write_bytes(m.encode(dict(shards=[piece])))
        stamps = [1]*7
        receipt = dict(request=["cpu",512,512,512,512,"score",42,2048,130560,
                                stamps,[1,1,2048,1,1,1,1]],calls=[[0,512,256,256]],rows=256,closed=True)
        out = root/"out"
        out.write_bytes(m.encode(receipt))
        pins = dict(kind="standard",identity="1"*64,contract="2"*64,scores="3"*64,
                    receipt=m.sha(out.read_bytes()),model=m.p.MINI["q4"],input=m.sha(ids.read_bytes()))
        rows = [dict(pos=i,stage="prefill",hidden=None,scores="4"*64,top=0,
                     target=None if i==511 else 0,nll=None if i==511 else float(1+(i==400)))
                for i in range(256,512)]
        summary,_ = compact.inspect(pins,receipt,ids,rows)
        private = root/"private"
        h = compact.publish(private,dict(schema="private.rows.v1",pins=pins,rows=rows,summary=summary))
        self.record = compact.replay(private,h,out,ids)
        patches = patch.multiple(m,SHAPE=shape,FULL=m.sha(self.wit.read_bytes()))
        patches.start()
        self.addCleanup(patches.stop)

    def check(self,c=0):
        return m.compare_block(self.record,c,self.seq,self.wit,self.tab)

    def test_partition(self):
        self.assertEqual(self.check()["nll_sum"],[255,255,256])
        pins,summary,_ = self.record
        pins["kind"]="wide"
        summary["route"]=["wide",512,128,512,"all","test"]
        with self.assertRaises(ValueError):
            self.check()
        self.record = pins,summary,{**dict.fromkeys(range(256)),**self.record[2]}
        delta = self.check()["candidate_minus_legacy_q4"]
        self.assertEqual((delta["peak_position"],delta["first_difference"]),(400,400))
        self.assertIsNone(delta["kl"])
        summary["route"][2]=64
        with self.assertRaises(ValueError):
            self.check()

    def test_input(self):
        for c in (1,559,-1,False):
            with self.assertRaises(ValueError):
                self.check(c)
        self.seq.write_bytes(self.seq.read_bytes()[:-4])
        with self.assertRaises(ValueError):
            self.check()

    def test_table(self):
        raw = self.tab.read_bytes()
        for drift in (raw[:-1],raw.replace(b"\t257\t",b"\t259\t",1),
                      raw.replace(b"\t1\t1\t",b"\t2\t1\t",1)):
            self.tab.write_bytes(drift)
            with self.assertRaises(ValueError):
                self.check()
