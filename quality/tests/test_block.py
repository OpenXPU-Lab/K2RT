# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import math
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
from k2rt_quality import block as b
from k2rt_quality.integrity import sha,canon


def put(path,data):
    if not isinstance(data,bytes):
        data=canon(data).encode()
    path.write_bytes(data)
    return sha(data)


def fixture(root,tag,x,y,diffs):
    bos=int(tag=="t")
    raw=struct.pack("<512i",*[i%8 for i in range(512)])
    seq=struct.pack("<i",1)+bytes(2044)+raw+bytes(4)
    raw=seq[:4]+raw[4:] if bos else raw
    p=dict(tag=tag,chunk=1,schema="block.compare.v1",model="b"*64,corpus=b.MINI["corpus"],
        sequence=put(root/"seq.i32",seq),add_bos=bos,vocab=8,bos_id=1 if bos else None,
        input=put(root/"ids.i32",raw),contract="c"*64,tokenizer="d"*64,vocab_receipt="e"*64)
    for side,mode in (("left",x),("right",y)):
        d=root/side
        d.mkdir()
        a=dict(mode=mode,model=p["model"],input=p["input"],exit=0,
            identity=sha(side.encode()),receipt=sha((side+"ok").encode()),
            binary="a"*64,loader="b"*64,environment="f"*64)
        p[side]=a
        scores=[bytes(32) for _ in range(512)]
        if side=="right":
            for i,word in diffs.items():
                scores[i]=bytes(28)+struct.pack("<f",word)
        start=256 if mode in ("MASK","OLD255") else 0
        a["scores"]=put(d/"scores.f32",b"".join(scores[start:511 if mode=="OLD255" else 512]))
        if mode in b.MODES:
            a.update(layout="repack",source=b.SOURCE)
            a["ledger"]=put(d/"ledger.jsonl",("".join(canon(e)+"\n" for e in b.ledger(p,a))).encode())
        elif mode=="OLD255":
            a.update(chunk=1,protocol=b.MINI["protocol"],extraction="d"*64)
        else:
            hidden=bytes(8192)
            put(d/"ids.i32",raw)
            plan=dict(source=dict(layers=22,vocab=8,m=64,ids=1))
            events=[[0,i*64,i*64,64,0,1+24*(i+1),1,524288,1,1,64,1,524288,1,i+1] for i in range(8)]
            receipt=dict(v="full75",model="2"*64,input=p["input"],events=events,
                batches=8,heads=8,rows=512,emitted=512,truncations=0,closed=True,
                hidden_bytes=4194304,score_bytes=16384,plan=plan,binding=[1,2,3])
            pins=dict(model="2"*64,plan=sha(canon(plan).encode()),
                receipt=put(d/"receipt.json",receipt),scores=a["scores"],
                identity=a["identity"],input=p["input"],contract=p["contract"],
                hidden=put(d/"hidden.f32",hidden*512))
            a.update(conversion="8"*64,positions=put(d/"positions.json",pins))
            route=dict(prefix=512,selection="ALL",dirty=0,capacity=512,vocab=8,binding=receipt["binding"],
                source=pins["model"],input=p["input"],contract=p["contract"],
                identity=a["identity"],plan=pins["plan"],receipt=pins["receipt"])
            index=[dict(position=i,source=i,returned=i,visible_rows=i+1,
                visible=sha(raw[:4*(i+1)]),target_index=i+1 if i<511 else None,
                stage="prefill",start=i//64*64,m=64,local=i%64,pick="ALL",
                padded_keys=256 if i<256 else 512,hidden=sha(hidden),scores=sha(scores[i]),target_nll=math.log(8))
                for i in range(512)]
            summary=dict(first=0,last=511,primary=512,targets=511,complete_512=True,
                         nll_sum=511*math.log(8),top1_hits=63,replay_checked=0,
                         restore_checked=0,physical_kv=False,price=None)
            standard=dict(start=256,stop=511,targets=255,nll_sum=255*math.log(8),top1_hits=31)
            a["index"]=put(d/"index.json",dict(route=route,index=index,summary=summary,standard=standard))
    return p


class Block(unittest.TestCase):
    def run_pair(self,x,y,tag="m",diffs=None,alter=None):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            p=fixture(d,tag,x,y,diffs or {})
            shape=("test",p["model"],p["sequence"],1025,8,p["add_bos"])
            if alter:
                alter(d,p)
            with patch.dict(b.P.MODELS,{tag:shape}):
                return b.inspect(d,put(d/"plan.json",p))

    def test_mask_boundaries(self):
        for x,y in (("ALL","SPLIT"),("SPLIT","CAP64"),("ALL","ALL")):
            r=self.run_pair(x,y,"t",{255:2.,256:2.,510:2.,511:2.})
            self.assertEqual(r["diagnostic"]["top1_agree"],508)
            self.assertEqual(r["standard"]["top1_agree"],253)
            self.assertEqual(r["changed_rows"],4)
            self.assertEqual(r["positions"][-1]["global_target"],1023)
        r=self.run_pair("MASK","ALL",diffs={255:9.,511:-0.})
        self.assertEqual(r["first_changed"],511)
        self.assertIsNone(r["diagnostic"])
        self.assertEqual(r["standard"]["mean_kl"],0.)
        r=self.run_pair("OLD255","MASK",diffs={511:1.})
        self.assertEqual(r["overlap"],[256,511])
        self.assertEqual(r["changed_rows"],0)

    def test_stack(self):
        r=self.run_pair("CAP64","STACK")
        self.assertEqual(r["standard"]["targets"],255)
        self.assertEqual(r["diagnostic"]["targets"],511)
        self.assertEqual(r["standard"]["top1_hits"],[31,31])
        self.assertEqual(r["changed_rows"],0)
        self.assertFalse(r["complete_corpus"])
        self.assertFalse(r["implementation_isolated"])

    def test_reject(self):
        for change in (lambda d,p:p["right"].update(loader="f"*64),
                       lambda d,p:p.update(chunk=2),lambda d,p:p.update(bos_id=2),
                       lambda d,p:p["right"].update(exit=False),
                       lambda d,p:put(d/"ids.i32",bytes(2048)),
                       lambda d,p:p["right"].update(ledger=put(d/"right/ledger.jsonl",b"{}\n")),
                       lambda d,p:p["right"].update(scores=put(d/"right/scores.f32",bytes(512*32+1)))):
            with self.assertRaises(ValueError):
                self.run_pair("ALL","SPLIT","t",alter=change)
        with self.assertRaises(ValueError):
            self.run_pair("MASK","ALL",diffs={0:float("inf")})
        with self.assertRaises(ValueError):
            self.run_pair("SPLIT","STACK",diffs={256:1.})
        with self.assertRaises(ValueError):
            self.run_pair("ALL","STACK")
        with self.assertRaises(ValueError):
            self.run_pair("SPLIT","STACK",alter=lambda d,p:put(d/"right/hidden.f32",bytes(8192)))


if __name__=="__main__":
    unittest.main()
