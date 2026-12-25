# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent)]
from k2rt_quality import compact, wide
from k2rt_quality.integrity import sha,canon


def file(path,data):
    raw=data if type(data) is bytes else canon(data).encode()
    path.write_bytes(raw)
    return sha(raw)


def cpu(d,pins,width,n,mode="all",*,change=False):
    first = 256 if mode=="score" else 0
    calls = []
    for i in range(0,n,width):
        end=min(i+width,n)
        calls.append([i,end-i,min(end-i,max(0,first-i)),max(0,end-first)])
    req=["cpu",max(n,512),512 if n>512 else 256,width,n,mode,2,2048,3,[1,2,1,0,0,0,0],[1,3,n*4,0,0,0,0]]
    receipt=dict(request=req,calls=calls,closed=True,rows=n-first)
    scores=bytearray((d/"scores.f32").read_bytes()[12*first:])
    if change:
        struct.pack_into("<f",scores,len(scores)-12,-0.0)
    p=dict(kind="standard",identity=sha(b"cpu"),model=pins["model"],input=pins["input"],
           contract=pins["contract"],receipt=file(d/"cpu.json",receipt),scores=file(d/"cpu.f32",bytes(scores)))
    out=compact.capture(p,d/"cpu.json",d/"ids.i32",d/"cpu.f32")
    return compact.replay(d/"cpu.private",file(d/"cpu.private",out),d/"cpu.json",d/"ids.i32")


def capture(d,pins):
    out=compact.capture(dict(pins,kind="wide"),d/"receipt.json",d/"ids.i32",d/"scores.f32",d/"hidden.f32")
    return compact.replay(d/"wide.private",file(d/"wide.private",out),d/"receipt.json",d/"ids.i32")


def fixture(d,width,n):
    model="1"*64
    plan=dict(prefix=n,capacity=max(n,512),edition="long" if n>512 else "short",source=dict(m=width,layers=2,vocab=3))
    ih=file(d/"ids.i32",bytes(n*4))
    return dict(model=model,input=ih,contract="2"*64,identity="3"*64,
                plan=sha(canon(plan).encode()),hidden=file(d/"hidden.f32",bytes(8192*n)),
                scores=file(d/"scores.f32",bytes(12*n)),
                receipt=file(d/"receipt.json",dict(plan=plan,model=model,input=ih)))


def geometry(r,p):
    plan=r["plan"]
    n,m=plan["prefix"],plan["source"]["m"]
    waves=[]
    for j,i in enumerate(range(0,n,m)):
        rows=min(n-i,m)
        waves.append(dict(position=i,m=rows,selection=0,keys=256*(1+(i+rows-1)//256),
                          query_tiles=[128,1] if rows==129 else [rows],
                          head_rows=rows,final_norm_rows=rows,revision=1+4*(j+1)))
        slices=2*((rows+127)//128)
        waves[-1].update(slices=slices,key_blocks=slices*((i+rows+511)//512),
                         row_kernels_expected=slices*(7 if i+rows<=512 else 10))
    return dict(geometry=dict(waves=waves))


class WideQuality(unittest.TestCase):
    def setUp(self):
        for ctx in (patch.dict(wide.MODELS,{"m":("test","1"*64,None,512,3,0,2,"fixture")}),
                    patch.object(wide,"owner_review",geometry)):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_full_and_short(self):
        for m in (128,129):
            for n,mode in ((m,"all"),(512,"all"),(512,"score"),(768,"all"),(1024,"all")):
                with tempfile.TemporaryDirectory() as tmp:
                    d=Path(tmp)
                    pins=fixture(d,m,n)
                    b=capture(d,pins)
                    a=cpu(d,pins,m,n,mode,change=True)
                    proof=d/"losses.json"
                    result=wide.paired(a,b,[d/"cpu.f32",d/"scores.f32"],save=proof)
                    self.assertEqual(result,wide.reaggregate(a,b,proof,sha(proof.read_bytes())))
                    self.assertEqual(result["first_score_word"],[n-1,0])
                    if n==512:
                        self.assertEqual(result["standard"]["targets"],255)
                        self.assertEqual(result["standard"]["mean_kl"],0)
                        self.assertEqual(b[1]["standard"]["top1_hits"],255)
                    else:
                        self.assertIsNone(result["standard"])
                        self.assertIsNone(b[1]["standard"])
                    if mode=="all":
                        self.assertEqual(result["diagnostic"]["targets"],n-1)
                    else:
                        self.assertIsNone(result["diagnostic"])
                    with self.assertRaises(ValueError):
                        wide.paired(a,b,[d/"scores.f32",d/"cpu.f32"])
                    a[1]["route"][3]=1
                    with self.assertRaises(ValueError):
                        wide.paired(a,b,[d/"cpu.f32",d/"scores.f32"])

    def test_shifted_tile(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            p=fixture(d,129,512)
            r=json.loads((d/"receipt.json").read_bytes())
            stats=geometry(r,p)
            stats["geometry"]["waves"][1]["query_tiles"]=[129]
            with patch.object(wide,"owner_review",return_value=stats),self.assertRaises(ValueError):
                capture(d,p)

    def test_long_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            p=fixture(d,129,768)
            b=capture(d,p)
            self.assertEqual(compact.compare(b,b)["shared"],768)
            a=cpu(d,p,128,768)
            for pair in ((a,b),(b,a)):
                with self.assertRaises(ValueError):
                    compact.compare(*pair)
            r=json.loads((d/"receipt.json").read_bytes())
            for field,value in (("edition","short"),("capacity",512)):
                with self.assertRaises(ValueError):
                    wide.schedule(p,dict(r,plan=dict(r["plan"],**{field:value})))
            stats=geometry(r,p)
            stats["geometry"]["waves"][3]["key_blocks"]=4
            with patch.object(wide,"owner_review",return_value=stats),self.assertRaises(ValueError):
                wide.schedule(p,r)
            stats=geometry(r,p)
            stats["geometry"]["waves"][3]["keys"]=512
            with patch.object(wide,"owner_review",return_value=stats),self.assertRaises(ValueError):
                wide.schedule(p,r)

    def test_reaggregate(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            pins=fixture(d,128,512)
            a=cpu(d,pins,128,512)
            scores=bytearray((d/"scores.f32").read_bytes())
            struct.pack_into("<f",scores,400*12+4,1.25)
            pins["scores"]=file(d/"scores.f32",bytes(scores))
            b=capture(d,pins)
            path=d/"losses.json"
            result=wide.paired(a,b,[d/"cpu.f32",d/"scores.f32"],save=path)
            pin=sha(path.read_bytes())
            self.assertEqual(result["standard"]["max_kl_position"],400)
            self.assertEqual(result["standard"]["top1_agree"],254)
            self.assertEqual(result,wide.reaggregate(a,b,path,pin))
            with self.assertRaises(FileExistsError):
                wide.paired(a,b,[d/"cpu.f32",d/"scores.f32"],save=path)
            data=json.loads(path.read_bytes())
            for key,value in (("arms",data["arms"][::-1]),("first",[400,0]),
                              ("points",data["points"][:-1]),("points",data["points"][::-1])):
                bad=file(path,dict(data,**{key:value}))
                with self.assertRaises(ValueError):
                    wide.reaggregate(a,b,path,bad)
            data["points"][400][1]=0
            with self.assertRaises(ValueError):
                wide.reaggregate(a,b,path,file(path,data))
