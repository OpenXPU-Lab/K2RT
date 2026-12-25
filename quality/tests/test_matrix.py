# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import struct
import sys
import unittest

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
from test_block import b,put,canon,sha
from k2rt_quality.matrix import matrix


class Matrix(unittest.TestCase):
    def trial(self,alter=None):
        with TemporaryDirectory() as t:
            root=Path(t)
            raw=bytes(2048)
            p=dict(tag="m",chunk=0,schema="block.compare.v1",model="c"*64,corpus=b.MINI["corpus"],
                sequence=put(root/"seq.i32",raw),add_bos=0,vocab=3,bos_id=None,
                input=put(root/"ids.i32",raw),contract="a"*64,tokenizer="d"*64,
                vocab_receipt="e"*64,runs={})
            for mode,pos in zip(b.MODES,[256,255,510,511],strict=True):
                folder=root/mode
                folder.mkdir()
                scores=[bytes(12) for _ in range(512)]
                scores[pos]=struct.pack("<fff",0.,0.,1.)
                a=p["runs"][mode]=dict(mode=mode,layout="repack",source=b.SOURCE,model=p["model"],
                    input=p["input"],exit=0,identity=sha(mode.encode()),receipt=sha((mode+"run").encode()),
                    binary="a"*64,loader="b"*64,environment="f"*64,
                    scores=put(folder/"scores.f32",b"".join(scores[256 if mode=="MASK" else 0:])))
                a["ledger"]=put(folder/"ledger.jsonl",("".join(canon(e)+"\n" for e in b.ledger(p,a))).encode())
            if alter:
                alter(p["runs"])
            with patch.dict(b.P.MODELS,{"m":("test",p["model"],p["sequence"],512,3,0)}):
                return matrix(root,put(root/"matrix.json",p))

    def test_six_edges(self):
        r=self.trial()["pairs"]
        self.assertEqual(len(r),6)
        self.assertEqual(r["MASK_ALL"]["rows"],256)
        self.assertEqual(r["ALL_SPLIT"]["rows"],512)
        self.assertEqual(r["MASK_SPLIT"]["standard"]["top1_agree"],253)
        self.assertEqual(r["ALL_CAP64"]["standard"]["top1_agree"],255)
        self.assertEqual(r["ALL_CAP64"]["first"],255)
        self.assertEqual(r["ALL_CAP64"]["changed"],2)

    def test_negative(self):
        for alter in (lambda a:a.pop("MASK"),lambda a:a["CAP64"].update(layout="raw"),
                      lambda a:a["ALL"].update(binary="f"*64),
                      lambda a:a["MASK"].update(receipt=a["ALL"]["receipt"]),
                      lambda a:a["CAP64"].update(ledger=a["SPLIT"]["ledger"])):
            with self.assertRaises(ValueError):
                self.trial(alter)


if __name__=="__main__":
    unittest.main()
