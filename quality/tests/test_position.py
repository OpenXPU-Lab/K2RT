# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
import struct
import tempfile
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE),str(HERE.parent),str(HERE.parents[1])]
from k2rt_quality import position as a
from k2rt_quality.integrity import sha,canon


def put(path,data):
    if not isinstance(data,bytes):
        data=canon(data).encode()
    path.write_bytes(data)
    return sha(data)


def sample(root,chunk=510):
    raw=struct.pack("<512i",*(j%8 for j in range(512)))
    key=put(root/"chunk.i32",raw)
    h=bytes(8192)
    z=bytes(32)
    points=a.FOCUS[chunk]
    p=dict(schema="mini.position.v1",cpu=a.CPU,f16=a.F16,input=key,chunk=chunk,
           indices={},cpu_rows={},**{k:a.MINI[k] for k in ("corpus","sequence","q4","protocol")})
    for k in ("tokenizer","slice_receipt","conversion","device_build","source","contract"):
        p[k]=sha(k.encode())
    for n in ([506,401] if chunk==510 else [506]):
        d=root/str(n)
        d.mkdir()
        first=400 if n==401 else 0
        count=n+6-first
        route=dict(prefix=n,selection=a.PROFILES[n],dirty=0,capacity=512,vocab=8,
            input=sha(raw[:4*(n+6)]),source=p["source"],contract=p["contract"],
            **{k:sha((k+str(n)).encode()) for k in ("identity","plan","receipt")})
        summary=dict(first=first,last=n+5,primary=count,targets=count-1,complete_512=n==506,
            replay_checked=6,restore_checked=0,physical_kv=False,price=None)
        index=[]
        for i in range(first,n+6):
            at=i//64*64 if i<n else i
            m=min(n-at,64) if i<n else 1
            index.append(dict(position=i,source=i,returned=i-first,visible_rows=i+1,
                visible=sha(raw[:4*(i+1)]),target_index=i+1 if i<n+5 else None,
                stage="prefill" if i<n else "teacher",start=at,m=m,local=i-at,
                pick="ALL" if i<n==506 else "LAST",padded_keys=256 if i<256 else 512,
                hidden=sha(h),scores=sha(z)))
            if i in points:
                put(d/f"{i}.scores.f32",z)
                put(d/f"{i}.hidden.f32",h)
        p["indices"][str(n)]=put(d/"index.json",dict(route=route,summary=summary,index=index))
    for name in a.ROLES if chunk==510 else a.ROLES[:-1]:
        d=root/name
        d.mkdir()
        profile={"matched":506,"short":401}.get(name,512)
        data=struct.pack("<8f",0,1,0,0,0,0,0,0) if name=="q4" else z
        meta=dict(cpu=a.CPU,weights=a.F16 if name=="f16" else a.MINI["q4"],
            input=sha(raw[:4*(407 if profile==401 else 512)]),chunk=chunk,profile=profile,
            selection=a.PROFILES.get(profile,"ALL"),receipt=sha(name.encode()),rows={})
        for i in ((400,) if name=="short" else points):
            meta["rows"][str(i)]=dict(visible=sha(raw[:4*(i+1)]),target=(i+1)%8,position=i,
                scores=put(d/f"{i}.scores.f32",data))
        p["cpu_rows"][name]=meta
    return p


class Position(unittest.TestCase):
    def run_case(self,chunk=510,alter=None):
        with tempfile.TemporaryDirectory() as path,patch.dict(a.MINI,vocab=8):
            root=Path(path)
            p=sample(root,chunk)
            if alter:
                alter(root,p)
            return a.inspect(root,put(root/"plan.json",p))

    def test_both(self):
        for c in a.FOCUS:
            public,local=self.run_case(c)
            self.assertEqual(set(public["points"]),set(a.FOCUS[c]))
            for i,r in public["points"].items():
                self.assertEqual(r["global_target"],512*c+i+1)
                self.assertEqual(local[i]["top1"]["q4"],1)
                self.assertFalse(r["edges"]["quant"]["top1_equal"])
                self.assertTrue(r["edges"]["endpoint"]["exact"])
                self.assertEqual(local[i]["first_word"]["quant"],1)
            self.assertNotIn('"top1":',canon(public))
            self.assertFalse(public["implementation_isolated"])

    def test_invalid(self):
        def contaminate(root,p,field,value):
            d=root/"506"/"index.json"
            obj=a.document(d,p["indices"]["506"])
            obj["index"][400][field]=value
            p["indices"]["506"]=put(d,obj)
        for alter in (
            lambda d,p:p["cpu_rows"]["q4"].update(cpu="f"*64),
            lambda d,p:p["cpu_rows"]["matched"].update(profile=512),
            lambda d,p:p["cpu_rows"]["short"]["rows"]["400"].update(target=0),
            lambda d,p:p["cpu_rows"]["f16"]["rows"].pop("459"),
            lambda d,p:p["indices"].pop("401"),
            lambda d,p:contaminate(d,p,"stage","replay"),
            lambda d,p:contaminate(d,p,"m",17),
            lambda d,p:contaminate(d,p,"visible","f"*64),
            lambda d,p:put(d/"401"/"400.scores.f32",bytes(36)),
            lambda d,p:put(d/"506"/"400.hidden.f32",bytes(8188)),
            lambda d,p:put(d/"chunk.i32",bytes(2048)),
            lambda d,p:p["cpu_rows"]["q4"]["rows"]["400"].update(
                scores=put(d/"q4"/"400.scores.f32",struct.pack("<f",float("nan"))+bytes(28)))):
            with self.subTest(alter=alter),self.assertRaises(ValueError):
                self.run_case(alter=alter)


if __name__=="__main__":
    unittest.main()
