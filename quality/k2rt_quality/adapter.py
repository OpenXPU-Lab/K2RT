# SPDX-License-Identifier: Apache-2.0
"""Read synchronized, closed Stack trajectories in controlled storage."""
import hashlib
import json
import math
from pathlib import Path
import struct
import sys

from .kv import walk, compare, saved_rows, FULL_LAST
from .integrity import canon, digest, require, sha, unique

STAGES=("prefill","teacher","replay","dirty","restore")
LEGACY_PROGRAM="79bcffae3825ea37545958a4c0d8580d23bb4c26af4406e7a932ab51a1e0eaf7"


class Rows:
    def __init__(self,fp,words,pin):
        self.fp,self.words,self.pin=fp,words,pin
        self.h=hashlib.sha256()

    def read(self):
        raw=self.fp.read(4*self.words)
        require(len(raw)==4*self.words,"short row")
        self.h.update(raw)
        return raw

    def take(self):
        raw=self.read()
        require(all(math.isfinite(f) for f, in struct.iter_unpack("<f",raw)),"nonfinite FP32")
        return sha(raw)

    def finish(self):
        require(self.fp.read(1)==b"" and self.h.hexdigest()==self.pin,"stream extent or digest")


def convert(p,doc,hidden,scores):
    require(doc["closed"] is True and type(doc["v"]) is int and doc["v"]==73,"closure")
    require(sha(canon(doc["plan"]).encode())==p["plan"],"plan drift")
    plan=doc["plan"]
    source=plan["source"]
    for k in ("model","input"):
        require(doc[k]==p[k],k)
    for k in ("prefix","selection","dirty"):
        require(canon(plan[k])==canon(p[k]),k)
    layers=p["layers"]
    b=doc.get("binding")
    require(type(b) is list and len(b)==3+7*layers and
            all(type(t) is int and 0<t<2**64 for t in b) and
            b[2]==int(p["model"][:16],16) and len(set(b[3:]))==7*layers,"binding")
    m=min(64,p["prefix"])
    capacity=p.get("capacity",256)
    require(("capacity" not in plan and capacity==256) or
            (capacity==512 and canon(plan.get("capacity"))=="512"), "plan capacity")
    cold=capacity*(1024*layers+4+8*m)+(2*layers+1)*8192
    require(canon([source[k] for k in ("layers","m","vocab","private")])==
            canon([layers,m,p["vocab"],cold]),"source")
    require(type(doc["events"]) is list,"events")
    heads=batches=cuts=emitted=total=0
    records=[]
    widths=[]
    for meta,event in zip(walk(p["prefix"],p["selection"],p["dirty"],layers,capacity=capacity),
                          doc["events"],strict=True):
        tag=meta["stage"]
        if tag=="cut":
            require(canon(event)==canon([5,p["prefix"],meta["revision"]]),"cut")
            cuts+=1
            records.append(dict(meta=meta,rows=[]))
            continue
        n=meta["download"]//8192
        heads+=int(n!=0)
        expected=[STAGES.index(tag),meta["pos"],meta["source"],meta["width"],meta["mode"],
                  meta["revision"],1,meta["upload"],1,1,n,int(n!=0),meta["download"],1,heads]
        require(canon(event)==canon(expected),f"append {batches}")
        rows=[]
        saved=saved_rows(meta)
        widths.append([n,saved])
        for j in range(saved):
            rows.append(dict(position=event[1]+event[3]-saved+j,hidden=hidden.take(),
                             scores=scores.take(),finite=True))
        batches+=1
        total+=event[3]
        emitted+=saved
        records.append(dict(meta=meta,rows=rows))
    hidden.finish()
    scores.finish()
    if p["selection"]==FULL_LAST:
        digest(p.get("program"))
        require(p["program"]!=LEGACY_PROGRAM and canon(doc.get("widths"))==canon(widths),
                "full-last program or widths")
    else:
        require("widths" not in doc,"legacy selection with extra widths")
    ops=layers*batches
    expected=dict(batches=batches,rows=total,heads=heads,emitted=emitted,truncations=cuts,
                  hidden_bytes=8192*emitted,
                  revision=1+(layers+2)*batches+cuts,uploads=7*layers,submissions=7*ops,
                  flash=ops,kv=[cold,ops,ops,total*layers*1024,ops,batches,total,6*cuts],
                  roots=[4,4,7,0,0,0])
    for k,v in expected.items():
        require(canon(doc[k])==canon(v),k)
    return records


def replay(root,pin):
    data=(root/"manifest.json").read_bytes()
    require(sha(data)==pin,"manifest")
    p=json.loads(data,object_pairs_hook=unique)
    require(p["selection"]!=FULL_LAST,"use independently pinned compact arms for full-last")
    for k in ("model","input","plan","contract"):
        digest(p[k])
    require(type(p["vocab"]) is int and 1<=p["vocab"]<=131072,"vocabulary")
    require(p["reference"]["identity"]!=p["candidate"]["identity"],"arm identity")
    records=[]
    for role in ("reference","candidate"):
        a=p[role]
        digest(a["identity"])
        folder=root/role
        raw=(folder/"receipt.json").read_bytes()
        require(sha(raw)==a["receipt"],"receipt")
        doc=json.loads(raw,object_pairs_hook=unique)
        with (folder/"hidden.f32").open("rb") as h,(folder/"scores.f32").open("rb") as z:
            records.append(convert(p,doc,Rows(h,2048,a["hidden"]),Rows(z,p["vocab"],a["scores"])))
    return dict(manifest=pin,**compare(p,*records))


if __name__=="__main__":
    try:
        _,folder,pin=sys.argv
        print(canon(replay(Path(folder),pin)))
    except (ValueError,TypeError,KeyError,OSError,OverflowError,IndexError) as e:
        print("HOLD",e,file=sys.stderr)
        sys.exit(1)
