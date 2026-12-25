# SPDX-License-Identifier: Apache-2.0
"""Consume two externally verified S256 free-running CLI captures in place."""
import json
from pathlib import Path
import struct
import sys

from .adapter import Rows
from .integrity import require, digest, sha, canon, unique
from .generation import ARMS,contract,paired


def pinned(path,pin,limit):
    with path.open("rb") as f:
        b=f.read(limit+1)
    require(0<len(b)<=limit and sha(b)==pin,path.name)
    return b


def inputs(folder,p,stop_pin):
    contract(p)
    require(p["capacity"]==256 and p["limit"]<=64 and len(p["eog"])<=64,"S256 geometry")
    prompt=pinned(folder/"prompt.i32",p["prompt"],1024)
    ends=pinned(folder/"end.i32",stop_pin,256)
    require(len(prompt)==4*p["prefix"] and all(0<=i<p["vocab"]
            for i, in struct.iter_unpack("<i",prompt)),"prompt extent or ID")
    require(ends==struct.pack("<%di"%len(p["eog"]),*p["eog"]),"terminator set")


def decode(folder,p,arm,record,plan_pin):
    require(set(record)=={"actual","plan","closed","teacher","scores","steps","stop","hidden"},
            "arm fields")
    require(record["actual"]==p[arm] and record["plan"]==plan_pin and record["closed"] is True
            and record["teacher"] is False,"identity or closure")
    raw=pinned(folder/"steps.i32",record["steps"],16*p["limit"])
    require(len(raw)%16==0,"partial step")
    steps=[list(x) for x in struct.iter_unpack("<iiii",raw)]
    require(steps[0][2]==-1,"initial fed")
    steps[0][2]=None
    with (folder/"hidden.f32").open("rb") as f:
        h=Rows(f,2048,record["hidden"])
        hashes=[h.take() for _ in steps]
        h.finish()
    receipt={k:v for k,v in record.items() if k!="hidden"}
    receipt["steps"]=steps
    return receipt,hashes


def replay(root,plan_pin,receipt_pin):
    def load(name,pin):
        return json.loads(pinned(root/name,pin,65536),object_pairs_hook=unique)
    p=load("natural.json",plan_pin)
    doc=load("binary.json",receipt_pin)
    require(set(doc)=={"end",*ARMS},"binary schema")
    digest(doc["end"])
    inputs(root,p,doc["end"])
    records,hidden={},{}
    for arm in ARMS:
        records[arm],hidden[arm]=decode(root/arm,p,arm,doc[arm],plan_pin)
    out=paired(p,records,plan_pin,receipt_pin,[root/k/"scores.f32" for k in ARMS])
    out["first_shared_hidden_difference"]=next((i for i in range(out["compared"])
        if hidden["reference"][i]!=hidden["candidate"][i]),None)
    out["exact_hidden"]=out["exact"] and out["first_shared_hidden_difference"] is None
    return out


if __name__=="__main__":
    try:
        _,root,plan_pin,receipt_pin=sys.argv
        r=replay(Path(root),plan_pin,receipt_pin)
        print(canon(r))
        sys.exit(0 if r["exact_scores"] and r["exact_hidden"] else 2)
    except (TypeError,KeyError,OSError,ValueError,OverflowError,struct.error) as exc:
        print("HOLD",exc,file=sys.stderr)
        sys.exit(1)
