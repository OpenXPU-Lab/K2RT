# SPDX-License-Identifier: Apache-2.0
"""Private Mini S512 row audit. Trust only externally reviewed capture receipts."""
from pathlib import Path
import json
import struct
import sys

from .contracts import MINI
from .metrics import compare, distribution, row
from .integrity import canon, digest, require, sha, unique
from .contracts import F16
from .integrity import blob, document, subset

FOCUS={510:(353,400,413,459),99:(341,)}
CPU="477b5aaffb738641bf4379bd4b52b5bbf846b7199820110d5cc08f67f9ac9f4d"
ANCHORS="97e0684ebd134a86d47ab747e3e4f04252cdb3ad4cb8aac9c26b0c253fae3599"
ROLES=("f16","q4","matched","short")
PROFILES={506:"ALL",401:"LAST"}


def device(root,key,p,raw,take,source,contract,v):
    # key is the pin returned by save_private after line 2 validates original streams.
    d=document(root/"index.json",key)
    r=d["route"]
    start=0 if p==506 else 400
    subset(r,dict(prefix=p,selection=PROFILES[p],dirty=0,capacity=512,vocab=v,
                  input=sha(raw[:4*(p+6)]),source=source,contract=contract))
    for k in ("identity","plan","receipt","source","contract"):
        digest(r[k])
    n=p+6-start
    subset(d["summary"],dict(first=start,last=p+5,primary=n,targets=n-1,
        complete_512=n==512,replay_checked=6,restore_checked=0,physical_kv=False,price=None))
    require(len(d["index"])==n,"coverage")
    out={}
    for j,q in enumerate(d["index"]):
        i=start+j
        at=i//64*64 if i<p else i
        m=min(p-at,64) if i<p else 1
        subset(q,dict(position=i,source=i,returned=j,visible_rows=i+1,
            visible=sha(raw[:4*(i+1)]),target_index=i+1 if i<p+5 else None,
            stage="prefill" if i<p else "teacher",start=at,m=m,local=i-at,
            pick=PROFILES[p] if i<p else "LAST",padded_keys=((at+m+255)//256)*256))
        digest(q["scores"])
        digest(q["hidden"])
        if i in take:
            hidden=blob(root/f"{i}.hidden.f32",q["hidden"],8192)
            row(hidden)
            z=blob(root/f"{i}.scores.f32",q["scores"],4*v)
            row(z)
            out[i]=z,hidden
    require(set(out)==set(take),"selection")
    return r,out


def edge(a,b,label):
    x,y=row(a),row(b)
    result=compare(x,y,label)
    first=next((i for i in range(len(x)) if a[4*i:4*i+4]!=b[4*i:4*i+4]),None)
    return dict(result,exact=first is None),first


def evaluate(data,label):
    edges={"quant":("f16","q4"),"cpu_partition":("q4","matched"),
           "backend":("matched","device"),"endpoint":("f16","device")}
    if "last" in data:
        edges.update(cpu_shape=("matched","short"),short_backend=("short","last"),
                     device_shape=("device","last"))
    require(set(data)==set(sum(edges.values(),())),"arm coverage")
    ids={}
    metrics={}
    for name,b in data.items():
        x=row(b)
        _,nll,top=distribution(x,label)
        ids[name]=top
        metrics[name]=dict(nll=nll,hit=top==label,
            rank=1+sum(t>x[label] or (t==x[label] and k<label) for k,t in enumerate(x)))
    scores,first={},{}
    for name,(a,b) in edges.items():
        scores[name],first[name]=edge(data[a],data[b],label)
    return dict(arms=metrics,edges=scores),dict(target=label,top1=ids,first_word=first)


def inspect(root,key):
    p=document(root/"plan.json",key)
    chunk=p["chunk"]
    require(type(chunk) is int and chunk in FOCUS,"chunk")
    take=FOCUS[chunk]
    subset(p,dict(schema="mini.position.v1",corpus=MINI["corpus"],sequence=MINI["sequence"],
                  protocol=MINI["protocol"],q4=MINI["q4"],f16=F16,cpu=CPU))
    for k in ("tokenizer","slice_receipt","conversion","device_build","source","contract"):
        digest(p[k])
    v=MINI["vocab"]
    raw=blob(root/"chunk.i32",p["input"],2048)
    ids=struct.unpack("<512i",raw)
    require(all(0<=i<v for i in ids),"token")
    dual=chunk==510
    require(set(p["indices"])==({"506","401"} if dual else {"506"}),"profiles")
    routes=[]
    rows={i:{} for i in take}
    hidden={}
    for s,pin in p["indices"].items():
        r,out=device(root/s,pin,int(s),raw,take if s=="506" else (400,),
                     p["source"],p["contract"],v)
        routes.append(r)
        for i,(z,h) in out.items():
            rows[i]["device" if s=="506" else "last"]=z
            if i==400:
                hidden[s]=h
    for field in ("identity","receipt","plan"):
        require(len({r[field] for r in routes})==len(routes),"duplicate route")
    names=ROLES if dual else ROLES[:-1]
    require(set(p["cpu_rows"])==set(names),"CPU coverage")
    receipts=set()
    for name in names:
        meta=p["cpu_rows"][name]
        profile={"matched":506,"short":401}.get(name,512)
        points=(400,) if profile==401 else take
        subset(meta,dict(cpu=CPU,weights=F16 if name=="f16" else MINI["q4"],
            input=sha(raw[:4*(407 if profile==401 else 512)]),chunk=chunk,
            profile=profile,selection=PROFILES.get(profile,"ALL")))
        digest(meta["receipt"])
        require(meta["receipt"] not in receipts,"CPU receipt reuse")
        receipts.add(meta["receipt"])
        require(set(meta["rows"])==set(map(str,points)),"CPU positions")
        for i in points:
            spec=meta["rows"][str(i)]
            subset(spec,dict(visible=sha(raw[:4*(i+1)]),target=ids[i+1],position=i))
            rows[i][name]=blob(root/name/f"{i}.scores.f32",spec["scores"],4*v)
    public,private={},{}
    history=document(Path(__file__).resolve().parent/"mini-anchors.json",ANCHORS)
    require(history["cpu"]==CPU,"CPU provenance")
    for i,data in rows.items():
        public[i],private[i]=evaluate(data,ids[i+1])
        public[i]["global_target"]=chunk*512+i+1
        anchor=history["blocks"][str(chunk)]["points"][str(i)]
        require(anchor["target"]==public[i]["global_target"],"global label")
        q=public[i]["edges"]["quant"]
        public[i]["historical_cpu_delta"]=dict(
            f16_nll=q["reference_nll"]-anchor["nll"][0],
            q4_nll=q["candidate_nll"]-anchor["nll"][1],
            kl=q["kl"]-anchor["edge_kl"][0],
            top1_agreement_reproduced=q["top1_equal"]==bool(anchor["edge_top1"][0]))
    return dict(plan=key,chunk=chunk,points=public,hidden_shape_equal=(
        hidden["506"]==hidden["401"] if dual else None),historical_device_identified=False,
        implementation_isolated=False,deploy=False,price=None),private


if __name__=="__main__":
    try:
        _,folder,key=sys.argv
        print(canon(inspect(Path(folder),key)[0]))
    except (KeyError,TypeError,ValueError,OSError,OverflowError,IndexError,AttributeError,RecursionError):
        print("HOLD: invalid position receipt",file=sys.stderr)
        sys.exit(1)
