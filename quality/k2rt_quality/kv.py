# SPDX-License-Identifier: Apache-2.0
"""Verify S256 physical slots and S256/S512 single-sequence teacher walks."""
from pathlib import Path
import json
import math
import struct
import sys

from .integrity import canon, digest, require, sha, unique

ALL,LAST,NONE,FULL_LAST = range(4)
TABLE = struct.pack("<256i",*range(256))


def physical(table_before,table_after,at,width,prior,updates,actual,status):
    """One layer. K and V each use 256 contiguous FP16 words per physical slot."""
    require(type(at) is type(width) is int and 0<=at and 1<=width<=129 and
            at+width<=256, "write extent")
    require(table_before==table_after==TABLE, "position table")
    require(canon(status)=="[0,0]", "K/V status")
    for item in (prior,updates,actual):
        require(type(item) is dict and set(item)=={"k","v"},"K/V coverage")
    for k in ("k","v"):
        x,u,y=prior[k],updates[k],actual[k]
        require(all(type(v) is bytes for v in (x,u,y)) and
                len(x)==len(y)==256*512 and len(u)==width*512,"FP16 extent")
        require(all(math.isfinite(f) for f, in struct.iter_unpack("<e",u)),"nonfinite update")
        first,last=at*512,(at+width)*512
        expected=x[:first]+u+x[last:]
        if expected!=y:
            offset=next(j for j,(a,b) in enumerate(zip(expected,y)) if a!=b)
            raise ValueError(f"{k} slot {offset//512} word {offset%512//2}")
    return {k:sha(v) for k,v in actual.items()}


def saved_rows(meta):
    return meta.get("head_rows",meta.get("download",0)//8192)


def walk(prefix,selection,dirty,layers,*,capacity=256):
    require(all(type(x) is int for x in (prefix,selection,dirty,layers,capacity)) and
            capacity in (256,512) and 1<=prefix<=capacity-6 and
            selection in (ALL,LAST,NONE,FULL_LAST) and dirty in (0,1)
            and layers in (22,42),"geometry")
    rev=1
    def append(stage,pos,source,m,mode):
        nonlocal rev
        n=(m,1,0)[mode]
        rev+=layers+2
        meta=dict(stage=stage,pos=pos,source=source,width=m,mode=mode,
                    revision=rev,upload=8192*m,download=8192*n,committed=True,
                    delivered=True,head_calls=int(n!=0),head_ok=bool(n),ready=True)
        if selection==FULL_LAST:
            meta["head_rows"]=int(n!=0)
        return meta
    for pos in range(0,prefix,64):
        m=min(64,prefix-pos)
        mode=selection
        if selection in (LAST,FULL_LAST):
            mode=NONE if pos+m<prefix else (ALL if selection==FULL_LAST else LAST)
        yield append("prefill",pos,pos,m,mode)
    for stage in ("teacher","replay","dirty","restore")[:2+2*dirty]:
        if stage!="teacher":
            rev+=1
            yield dict(stage="cut",keep=prefix,revision=rev,ready=True)
        for j in range(prefix,prefix+6):
            yield append(stage,j,j+6*(stage=="dirty"),1,LAST)


def inspect(plan,records):
    prefix=plan["prefix"]
    expected=walk(prefix,plan["selection"],plan["dirty"],plan["layers"],
                  capacity=plan.get("capacity",256))
    stream=iter(records)
    scores={}
    for i,meta in enumerate(expected):
        record=next(stream,None)
        require(type(record) is dict and set(record)=={"meta","rows"} and
                canon(record["meta"])==canon(meta), f"event {i}")
        stage=meta["stage"]
        rows=record["rows"]
        require(type(rows) is list and len(rows)==saved_rows(meta),
                f"output extent {i}")
        for j,r in enumerate(rows):
            pos=meta["pos"]+meta["width"]-len(rows)+j
            require(set(r)=={"position","hidden","scores","finite"} and r["finite"] is True
                    and type(r["position"]) is int and r["position"]==pos,"output row")
            digest(r["hidden"])
            digest(r["scores"])
            pair=(r["hidden"],r["scores"])
            if stage in ("replay","restore"):
                require(pair==scores["teacher",pos],f"{stage} mismatch at {pos}")
            scores[stage,pos]=pair
    end=object()
    require(next(stream,end) is end,"extra event or retry")
    return scores


def compare(plan,a,b):
    x,y=inspect(plan,a),inspect(plan,b)
    require(x.keys()==y.keys(),"coverage")
    for key in x:
        require(x[key][0]==y[key][0],f"Y mismatch {key}")
        require(x[key][1]==y[key][1],f"logits mismatch {key}")
    return dict(returned_rows=len(x),exact_returned=True,physical_kv_verified=False,
                greedy_verified=False,deploy=False)


def replay(folder,plan_sha,receipt_sha):
    def read(name,pin):
        raw=(folder/name).read_bytes()
        require(sha(raw)==pin,name)
        return json.loads(raw,object_pairs_hook=unique)
    p=read("stack-plan.json",plan_sha)
    arms=("reference","candidate")
    require(set(p)=={"prefix","selection","dirty","layers","contract",*arms},"plan")
    require(p["selection"]!=FULL_LAST,"full-last requires a physical width receipt")
    for k in ("contract",*arms):
        digest(p[k])
    require(p["reference"]!=p["candidate"],"arm identity")
    r=read("stack-receipt.json",receipt_sha)
    require(set(r)==set(arms),"arms")
    for arm in arms:
        rec=r[arm]
        require(set(rec)=={"plan","actual","events","closed"} and rec["closed"] is True
                and rec["plan"]==plan_sha and rec["actual"]==p[arm] and
                type(rec["events"]) is list,"receipt")
    return dict(plan=plan_sha,receipt=receipt_sha,**compare(p,*(r[k]["events"] for k in arms)))


if __name__=="__main__":
    try:
        _,folder,plan,receipt=sys.argv
        print(canon(replay(Path(folder),plan,receipt)))
    except (KeyError,ValueError,OSError,OverflowError,TypeError) as exc:
        print("HOLD",exc,file=sys.stderr)
        sys.exit(1)
