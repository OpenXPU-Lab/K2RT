# SPDX-License-Identifier: Apache-2.0
"""Private single-block comparator. Consumes controller-approved, immutable captures."""
from pathlib import Path
from contextlib import ExitStack
import hashlib
import json
import math
import struct
import sys

from .contracts import MINI
from .metrics import compare, row
from .integrity import canon, digest, require, sha, unique
from .integrity import blob,document,subset
from . import contracts as P

MODES={"MASK":(512,512,256),"ALL":(512,512,0),"SPLIT":(512,64,0),"CAP64":(64,64,0)}
SOURCE="c4db46277cf741a76fae58ea4126215cba637ecd146e9c8322358888778ef13d"


def inputs(root,p):
    tag,c=p["tag"],p["chunk"]
    require(tag in ("m","t") and type(c) is int,"model or chunk")
    _,model,seq,n,v,bos,*_=P.MODELS[tag]
    require(0<=c<n//512,"incomplete block")
    subset(p,dict(schema="block.compare.v1",model=model,corpus=MINI["corpus"],
                  sequence=seq,add_bos=bos,vocab=v))
    for k in ("contract","tokenizer","vocab_receipt"):
        digest(p[k])
    full=blob(root/"seq.i32",seq,n*4)
    raw=full[c*2048:(c+1)*2048]
    if bos:
        bid=p["bos_id"]
        require(type(bid) is int and 0<=bid<v and struct.unpack_from("<i",full)[0]==bid,"BOS")
        raw=full[:4]+raw[4:]
    else:
        require(p["bos_id"] is None,"no BOS substitution")
    require(raw==blob(root/"ids.i32",p["input"],2048),"actual decode input")
    ids=struct.unpack("<512i",raw)
    require(all(0<=j<v for j in ids),"invalid ID")
    return raw,ids


def ledger(p,a):
    mode=a["mode"]
    cap,width,first=MODES[mode]
    require(a["layout"] in ("repack","raw"),"layout")
    events=[dict(op="manifest",schema="block75.v1",model=p["model"],input=p["input"],
        mode=mode,layout=a["layout"],vocab=p["vocab"],ctx=512,batch=cap,ubatch=cap,
        threads=4,kv="f16",fa=True)]
    for i in range(0,512,width):
        events.append(dict(op="append",at=i,m=width,skip=max(0,first-i),
                           cursor=i+width,emitted=i+width-first))
    return events+[dict(op="complete",rows=512-first,bytes=(512-first)*4*p["vocab"])]


def cpu(folder,p,a):
    require(a["source"]==SOURCE,"CPU source")
    for k in ("binary","loader","environment","ledger"):
        digest(a[k])
    path=folder/"ledger.jsonl"
    require(path.is_file() and not path.is_symlink() and path.stat().st_size<=16384,"ledger size")
    data=blob(path,a["ledger"],path.stat().st_size)
    require(data.endswith(b"\n") and b"\r" not in data,"ledger ending")
    events=[json.loads(s,object_pairs_hook=unique) for s in data.splitlines()]
    require(canon(events)==canon(ledger(p,a)),"CPU calls")
    return MODES[a["mode"]][2],None


def stack(folder,p,a,raw):
    # index.json contains canonical report returned by reviewed review75.capture.
    for k in ("conversion","binary","loader","environment","index","positions"):
        digest(a[k])
    pins=document(folder/"positions.json",a["positions"])
    require(set(pins)=={"model","input","plan","receipt","hidden","scores","contract","identity"},
            "line 2 pins")
    for x in pins.values():
        digest(x)
    subset(pins,dict(input=p["input"],scores=a["scores"],identity=a["identity"],contract=p["contract"]))
    require(blob(folder/"ids.i32",pins["input"],2048)==raw,"device tokens")
    receipt=document(folder/"receipt.json",pins["receipt"])
    layers=receipt["plan"]["source"]["layers"]
    require(type(layers) is int and 0<layers<=256,"layer count")
    subset(receipt["plan"]["source"],dict(vocab=p["vocab"],m=64,ids=1))
    require(sha(canon(receipt["plan"]).encode())==pins["plan"],"device plan")
    events=[[0,i*64,i*64,64,0,1+(layers+2)*(i+1),1,524288,1,1,64,1,524288,1,i+1]
            for i in range(8)]
    subset(receipt,dict(v="full75",model=pins["model"],input=pins["input"],events=events,
        batches=8,heads=8,rows=512,emitted=512,truncations=0,closed=True,
        hidden_bytes=4194304,score_bytes=2048*p["vocab"]))
    d=document(folder/"index.json",a["index"])
    subset(d["route"],dict(prefix=512,selection="ALL",dirty=0,capacity=512,
        vocab=p["vocab"],source=pins["model"],input=p["input"],contract=p["contract"],
        identity=pins["identity"],plan=pins["plan"],receipt=pins["receipt"],binding=receipt["binding"]))
    subset(d["standard"],dict(start=256,stop=511,targets=255))
    subset(d["summary"],dict(first=0,last=511,primary=512,targets=511,complete_512=True,
                             replay_checked=0,restore_checked=0,physical_kv=False,price=None))
    require(len(d["index"])==512,"index coverage")
    with (folder/"hidden.f32").open("rb") as f:
        total=hashlib.sha256()
        for i,q in enumerate(d["index"]):
            h=f.read(8192)
            require(len(h)==8192,"short hidden")
            row(h)
            total.update(h)
            subset(q,dict(position=i,source=i,returned=i,visible_rows=i+1,
                visible=sha(raw[:4*(i+1)]),target_index=i+1 if i<511 else None,
                stage="prefill",start=i//64*64,m=64,local=i%64,pick="ALL",
                padded_keys=256 if i<256 else 512,hidden=sha(h)))
        require(not f.read(1) and total.hexdigest()==pins["hidden"],"hidden stream")
    return 0,d


def bridge(a,b):
    require(a["identity"]!=b["identity"],"same run")
    x,y=a["mode"],b["mode"]
    if x=="OLD255" and y=="MASK":
        return "historical_overlap"
    if x in ("SPLIT","CAP64") and y=="STACK":
        return "cpu_to_stack"
    require(x in MODES and y in MODES,"unsupported edge")
    for k in ("binary","loader","environment"):
        require(a[k]==b[k],"CPU runtime drift")
    if a["layout"]!=b["layout"]:
        require(x==y and a["layout"]=="repack","packing control")
        return "packing_policy"
    if x==y:
        return "repeat"
    return {("MASK","ALL"):"output_mask",("ALL","SPLIT"):"submission_width",
            ("SPLIT","CAP64"):"batch_capacity"}[x,y]


def aggregate(points):
    n=len(points)
    def mean(k):
        return math.fsum(r[k] for r in points)/n
    def perplexity(k):
        z=mean(k)
        return math.exp(z) if z<math.log(sys.float_info.max) else None
    worst=max(points,key=lambda r:r["kl"])
    return dict(targets=n,nll=[math.fsum(r[k] for r in points)
        for k in ("reference_nll","candidate_nll")],ppl=[perplexity(k)
        for k in ("reference_nll","candidate_nll")],mean_kl=mean("kl"),
        max_kl=worst["kl"],max_kl_position=worst["position"],signed_nll=mean("signed_nll"),
        top1_agree=sum(r["top1_equal"] for r in points),top1_hits=[sum(r["hits"][j]
        for r in points) for j in range(2)],rmse=math.sqrt(math.fsum(
        r["rmse"]**2 for r in points)/n),linf=max(r["linf"] for r in points))


def inspect(root,key):
    p=document(root/"plan.json",key)
    raw,ids=inputs(root,p)
    left,right=p["left"],p["right"]
    kind=bridge(left,right)
    v=p["vocab"]
    streams=[]
    points=[]
    first=None
    changed=0
    with ExitStack() as files:
        for side,a in (("left",left),("right",right)):
            folder=root/side
            for field in ("scores","identity","receipt"):
                digest(a[field])
            subset(a,dict(model=p["model"],input=p["input"],exit=0))
            if a["mode"]=="OLD255":
                subset(a,dict(chunk=p["chunk"],protocol=MINI["protocol"]))
                for field in ("binary","loader","extraction"):
                    digest(a[field])
                start,index=256,None
            elif a["mode"]=="STACK":
                start,index=stack(folder,p,a,raw)
            else:
                start,index=cpu(folder,p,a)
            path=folder/"scores.f32"
            require(path.is_file() and not path.is_symlink(),"scores file")
            streams.append((files.enter_context(path.open("rb")),hashlib.sha256(),
                            a["scores"],start,511 if a["mode"]=="OLD255" else 512,index))
        lo=max(s[3] for s in streams)
        hi=min(s[4] for s in streams)
        for i in range(512):
            pair=[]
            for f,total,pin,start,stop,index in streams:
                if not start<=i<stop:
                    continue
                z=f.read(4*v)
                require(len(z)==4*v,"short row")
                total.update(z)
                if index:
                    require(sha(z)==index["index"][i]["scores"],"score index")
                pair.append((z,row(z)))
            if len(pair)!=2:
                continue
            (a,x),(b,y)=pair
            if a!=b:
                changed+=1
                if first is None:
                    first=i
            if i==511:
                continue
            label=ids[i+1]
            stats=compare(x,y,label)
            if kind=="cpu_to_stack":
                subset(streams[1][-1]["index"][i],dict(target_nll=stats["candidate_nll"]))
            hits=[z.index(max(z))==label for z in (x,y)]
            points.append(dict(stats,position=i,global_target=512*p["chunk"]+i+1,hits=hits,exact=a==b))
        for f,total,pin,*_ in streams:
            require(not f.read(1) and total.hexdigest()==pin,"stream identity or EOF")
    standard=aggregate([r for r in points if 256<=r["position"]<511])
    require(standard["targets"]==255,"Wiki mask")
    diagnostic=aggregate(points) if lo==0 else None
    if kind=="cpu_to_stack":
        d=streams[1][-1]
        for ref,observed in ((standard,d["standard"]),(diagnostic,d["summary"])):
            subset(observed,dict(nll_sum=ref["nll"][1],top1_hits=ref["top1_hits"][1]))
    return dict(plan=key,edge=kind,chunk=p["chunk"],overlap=[lo,hi],changed_rows=changed,
        first_changed=first,standard=standard,diagnostic=diagnostic,positions=points,
        complete_corpus=False,implementation_isolated=False,deploy=False,price=None)


if __name__=="__main__":
    try:
        _,folder,key=sys.argv
        r=inspect(Path(folder),key)
        print(canon(r))
        if r["edge"] in ("repeat","historical_overlap") and r["changed_rows"]:
            sys.exit(2)
    except (KeyError,ValueError,TypeError,IndexError,AttributeError,OverflowError,OSError,RecursionError):
        print("HOLD: invalid block evidence",file=sys.stderr)
        sys.exit(1)
