# SPDX-License-Identifier: Apache-2.0
"""Cross-check the line 2 private feedback73 verdict without exporting IDs."""
from pathlib import Path
import json
import struct
import sys

from .metrics import row
from .integrity import canon, digest, document, require, sha, unique
from .natural import inputs,pinned
from .generation import ARMS
from .adapter import Rows


def capture(root,pins,p,prefix,count):
    raw=pinned(root/(prefix+"steps.i32"),pins[prefix+"steps"],16*127)
    require(len(raw)==count*16,"step count")
    out=[]
    with (root/(prefix+"hidden.f32")).open("rb") as h,(root/(prefix+"scores.f32")).open("rb") as z:
        hrows=Rows(h,2048,pins[prefix+"hidden"])
        import hashlib
        total=hashlib.sha256()
        for index,pos,fed,selected in struct.iter_unpack("<4i",raw):
            data=z.read(4*p["vocab"])
            require(len(data)==4*p["vocab"],"short score row")
            scores=row(data)
            require(scores.index(max(scores))==selected,"incorrect choice")
            out.append(((index,pos,fed),(hrows.take(),sha(data),selected)))
            total.update(data)
        require(not z.read(1) and total.hexdigest()==pins[prefix+"scores"],"score stream")
        hrows.finish()
    return out


def reconcile(a,b,p,report,review,status,*,indexed=False):
    n=len(a)
    require(1<=n<=p["limit"] and len(b)==2*n-1,"trajectory lengths")
    terminal=[choice[2] in p["eog"] for _,choice in a]
    require(not any(terminal[:-1]) and (terminal[-1] or n==p["limit"]),"stop")
    teacher,replay=b[:n],b[n:]
    for series,start in ((a,0),(teacher,0),(replay,1)):
        for j,(coord,_) in enumerate(series,start):
            fed=a[j-1][1][2] if j else -1
            require(coord==(j,p["prefix"]-1+j,fed),"input lineage")
    edges={"teacher":(a,teacher,0)}
    if n>1:
        edges.update(replay=(a[1:],replay,1),replay_vs_teacher=(teacher[1:],replay,1))
    require(set(review["agreement"])==set(edges),"coverage")
    different=0
    counts={}
    for name,(left,right,start) in edges.items():
        c=dict(rows=len(left),hidden=0,scores=0,choices=0,first=None)
        for i,((_,x),(_,y)) in enumerate(zip(left,right,strict=True),start):
            if x!=y:
                different+=int(name!="replay_vs_teacher")
                if c["first"] is None:
                    c["first"]=dict(index=i,stream="hidden" if x[0]!=y[0] else "scores",
                                    point=("prompt_last" if i==0 else "first_decode" if i==1 else "later_decode"))
            for k,u,v in zip(("hidden","scores","choices"),x,y):
                c[k]+=int(u!=v)
        actual=review["agreement"][name].copy()
        if actual["first"] is not None:
            first=actual["first"].copy()
            word=first.pop("word")
            require(type(word) is int and 0<=word<(2048 if first["stream"]=="hidden" else p["vocab"]),
                    "private first word")
            actual["first"]=first
        require(canon(actual)==canon(c),"comparison summary "+name)
        counts[name]=c
    require(canon([review["decisions"],review["content"],review["decode_rows"],review["exact"],
                   review["price"],review["hardware_verified"]])==
            canon([n,n-int(terminal[-1]),n-1,different==0,None,False]),"verdict")
    require(canon([report["decisions"],report["heads"],report["different_rows"],report["closed"]])==
            canon([n,3*n-1,different,True]),"caller verdict")
    if not indexed:
        require(type(status) is int and status==(4 if different else 0),"process status")
    return dict(agreement=counts,decisions=n,decode_reuse_observed=n>1,exact=not different,
                returncode=status,deploy=False,price=None)


def check(root,pin,verdict,verdict_pin,status):
    def read(path,key):
        return json.loads(pinned(path,key,1<<20),object_pairs_hook=unique)
    pins=read(root/"pins.json",pin)
    p=read(root/"natural.json",pins["natural"])
    require(pins["arm"] in ARMS and pins["identity"]==p[pins["arm"]] and
            pins["input"]==p["prompt"],"arm")
    inputs(root,p,pins["end"])
    report=read(root/"receipt.json",pins["receipt"])
    plan=report["plan"]
    require(plan["kind"]=="feedback73" and sha(canon(plan).encode())==pins["plan"] and
            report["model"]==pins["model"] and report["input"]==pins["input"] and
            report["end"]==pins["end"] and
            canon([plan["prefix"],plan["limit"],plan["source"]["vocab"]])==
            canon([p["prefix"],p["limit"],p["vocab"]]),"receipt binding")
    n=report["decisions"]
    require(type(n) is int and 1<=n<=p["limit"],"decision count")
    review=read(verdict,verdict_pin)
    return reconcile(capture(root,pins,p,"",n),capture(root,pins,p,"fixed_",2*n-1),
                     p,report,review,status)


def history(prefix,n,layers):
    revision = 1
    emitted = 0
    for stage in range(2+int(n>1)):
        if stage:
            revision += 1
            yield [5,stage,0 if stage==1 else prefix,revision]
        pos = 0 if stage<2 else prefix
        while pos<prefix+n-1:
            m = min(64,prefix-pos) if pos<prefix else 1
            out = int(pos+m>=prefix)
            revision += layers+2
            emitted += out
            yield [stage,pos,m,2-out,revision,1,m*8192,1,1,out,out,out*8192,1,emitted]
            pos += m


def compact_rows(root,pins,p,n,saved=None):
    """Keep natural decisions in order. Fixed rows store only changed commitments."""
    if saved is None:
        a = capture(root,pins,p,"",n)
        b = capture(root,pins,p,"fixed_",2*n-1)
    else:
        def recover(prefix,count):
            raw = pinned(root/(prefix+"steps.i32"),pins[prefix+"steps"],16*127)
            require(len(raw)==16*count,"step extent")
            rows = []
            for j,(idx,pos,fed,chosen) in enumerate(struct.iter_unpack("<4i",raw)):
                natural = saved["natural"][j if j<n else j-n+1]
                entry = saved["changes"].get(str(j),natural) if prefix else natural
                h,z,t = entry
                digest(h)
                digest(z)
                require(type(t) is int and t==chosen and 0<=t<p["vocab"], "retained decision")
                rows.append(((idx,pos,fed),(h,z,t)))
            return rows
        a,b = recover("",n),recover("fixed_",2*n-1)
    natural = [list(t) for _,t in a]
    changes = {str(j):list(t) for j,(_,t) in enumerate(b)
               if list(t)!=natural[j if j<n else j-n+1]}
    result = dict(natural=natural,changes=changes)
    if saved is not None:
        require(canon(result)==canon(saved),"noncanonical feedback rows")
    return a,b,result


def unified(index,key,tag,root,inputs_dir,*,saved=None,modules=None):
    from .contracts import MODELS
    from .trajectory import owner_modules
    generation,evidence = modules or owner_modules()
    manifest = document(index,key)
    arm, = [a for a in manifest["arms"] if a["tag"]==tag]
    p = document(root/"natural.json",arm["policy"])
    r = document(root/"out",arm["report"])
    inputs(inputs_dir,p,r["end"])
    plan = r["plan"]
    src = plan["source"]
    generation.bounds(plan,p["eog"])
    layers = MODELS[tag][6]
    require(p["candidate"]==manifest["program"] and
            canon([plan["kind"],plan["prefix"],plan["limit"],src["layers"],src["vocab"],
                   r["model"],r["input"],p["vocab"]])==
            canon(["feedback73",p["prefix"],p["limit"],layers,MODELS[tag][4],
                   MODELS[tag][1],p["prompt"],MODELS[tag][4]]), "feedback policy")
    n = arm["decisions"]
    require(type(n) is int and 1<=n<=p["limit"],"decisions")
    outputs = arm["outputs"]
    require(set(outputs)=={s+f for s in ("","fixed_")
                           for f in ("steps.i32","scores.f32","hidden.f32")}, "output names")
    pins = {name.split(".")[0]:v for name,v in outputs.items()}
    for pin in pins.values():
        digest(pin)
    a,b,rows = compact_rows(root,pins,p,n,None if saved is None else saved["rows"])
    tokens = [t[2] for _,t in a]
    hit = int(tokens[-1] in p["eog"])
    prefix = p["prefix"]
    events = list(history(prefix,n,layers))
    ops = [(e[1],e[2],0,-1) if e[0]==5 else tuple(e[:4]) for e in events]
    evidence.audit(src,r["binding"],ops,r["samples"])
    require(r["binding"][2]==int(r["model"][:16],16) and not any(r["samples"][-1][-1]),
            "epoch or unexpected path")
    live,peak,count = r["arena"]
    require(evidence.word_list(r["arena"],3) and live==src["reserved"]<=peak<=src["arena"]
            and count==1,"arena")
    batches = 2*((prefix+63)//64)+3*(n-1)
    expected = dict(v="feedback73",decisions=n,content=n-hit,eog=hit,kv_rows=prefix+n-1,
                    revision=events[-1][4],batches=batches,rows=2*prefix+3*(n-1),heads=3*n-1,
                    uploads=7*layers,submissions=7*layers*batches,flash=layers*batches,
                    events=events,roots=[4,4,7,0,0,0],closed=True)
    require(canon({k:r[k] for k in expected})==canon(expected), "feedback counters")
    require(canon([arm[k] for k in ("events","heads","submitted","flash","eog","content")])==
            canon([len(events),r["heads"],r["submissions"],r["flash"],hit,n-hit]), "outer counters")
    exact = r["different_rows"]==0
    verdict = dict(agreement=arm["stats"],decisions=n,content=n-hit,decode_rows=n-1,
                   exact=exact,price=None,hardware_verified=False)
    result = reconcile(a,b,p,r,verdict,None,indexed=True)
    result.pop("returncode")  # No independent process exit field in this index.
    result.update(content=n-hit,distinct=len(set(tokens)),stop="eog" if hit else "limit",
                  physical_kv_verified=False)
    packet = dict(schema="private.feedback.v1",manifest=key,tag=tag,rows=rows,summary=result)
    if saved is not None:
        require(canon(packet)==canon(saved),"feedback evidence")
    return packet


if __name__=="__main__":
    try:
        _,folder,pin,verdict,verdict_pin,status=sys.argv
        r=check(Path(folder),pin,Path(verdict),verdict_pin,int(status))
        print(canon(r))
        sys.exit(r["returncode"])
    except (ValueError,TypeError,KeyError,IndexError,OverflowError,OSError,struct.error,AttributeError) as exc:
        print("HOLD",exc,file=sys.stderr)
        sys.exit(1)
