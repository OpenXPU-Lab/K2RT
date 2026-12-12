"""Strict, offline route and ABI comparison. Consumes no model bytes."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def require(v,msg):
    if not v:
        raise ValueError(msg)


def routes(path):
    rows=list(csv.DictReader(path.open(encoding="ascii"), delimiter="\t"))
    weights={}
    used=set()
    phases={n:[] for n in range(1,7)}
    pending=[]
    for i,r in enumerate(rows,1):
        s,p,m,n,k,a,b=(int(r[f]) for f in ("seq","phase","m","n","k","id","second"))
        require(s==i and r["rc"]=="0","missing or failed ABI call")
        if r["op"]=="W":
            require(a not in weights and b==0 and m==0,"mutable weight")
            weights[a]=(n,k)
            continue
        used.update(i for i in (a,b) if i)
        if p==0:
            continue
        require(p in phases,"invalid phase")
        require(weights.get(a)==(2*n if b else n,k),"weight role")
        if b:
            require(r["op"]=="G" and weights[b]==(k,n),"down projection")
        else:
            require(r["op"]=="F","unexpected linear")
        if n!=130560:
            pending.append((p,m,n,k,a,b,s))
            continue
        require(k==2048 and pending,"missing backbone")
        full=not any(v[5] for v in pending)
        pattern=[(2560,2048),(2048,2048)]
        pattern+=([(12288,2048),(2048,6144)] if full else [(6144,2048)])
        widths=[(v[2],v[3]) for v in pending]
        require(widths==pattern*42 and {v[0] for v in pending}=={p} and
                len({v[1] for v in pending})==1,"skipped layer, altered dispatch or phase")
        ids=[u for v in pending for u in v[4:6] if u]
        require(len(set(ids+[a]))==169,"missing distinct layer parameters")
        phases[p].append(dict(first_seq=pending[0][6],last_seq=s,rows=pending[0][1],head_rows=m,
                              qkv=42,projection=42,gate_up=42 if full else 0,
                              down=42 if full else 0,gated_mlp=0 if full else 42,
                              head=1,sdk_linear_calls=len(ids)+1))
        pending.clear()
    require(not pending and len(used)==169 and used<=weights.keys(),"incomplete trace")
    idle=sorted(weights.keys()-used)
    if idle:
        require(idle==[1] and used==set(range(2,171)) and weights[1]==weights[170]==(130560,2048)
                and all(weights[j]!=(130560,2048) for j in range(2,170)),"unexplained upload")
    summary={}
    for phase,steps in phases.items():
        prompt,requests=[(4,1),(8,1),(32,8),(72,8),(72,8),(14,1)][phase-1]
        require(sum(t["rows"] for t in steps)==prompt+3*requests and
                sum(t["head_rows"] for t in steps)==4*requests,"token accounting")
        summary[phase]=dict(steps=steps,prompt=prompt,requests=requests,
                            generated=4*requests,fc=sum(t["sdk_linear_calls"] for t in steps))
    return dict(events_sha=hashlib.sha256(path.read_bytes()).hexdigest(),events=len(rows),
                uploaded=len(weights),unused=idle,effective=len(used),
                kept=sum(r["keep"]=="1" for r in rows),groups=summary)


def compare(events,control,trial):
    def calls(path):
        doc=json.loads(path.read_bytes())
        require(doc["trace"]==events,"capture mismatch")
        return doc["calls"]
    first,second=calls(control),calls(trial)
    require(len(first)==len(second)>0,"incomplete replay")
    results={}
    selected={}
    for a,b in zip(first,second):
        key=["seq","label","weight","second","op","m","n","k","phase","x","expected"]
        require(all(a[k]==b[k] for k in key),"different replay inputs")
        details=results.setdefault(a["label"],dict(calls=0,words=0,cross_mismatch=[],
                   control_vs_capture=0,k2rt_vs_capture=0,control_word_diff=0,k2rt_word_diff=0))
        details["calls"]+=1
        details["words"]+=a["m"]*(a["k"] if a["op"]=="G" else a["n"])
        for row,arm in ((a,"control"),(b,"k2rt")):
            details[f"{arm}_vs_capture"]+=row["expected"]!=row["y"]
            details[f"{arm}_word_diff"]+=row["word_diff"]
        if a["y"]!=b["y"]:
            details["cross_mismatch"].append(dict(seq=a["seq"],phase=a["phase"],
                    mnk=[a["m"],a["n"],a["k"]],op=a["op"],
                    rows=[j for j,(u,v) in enumerate(zip(a["row_sha"],b["row_sha"])) if u!=v]))
        if a["label"]=="original":
            selected[a["seq"]]=[a["y"],b["y"]]
        if a["label"]=="repeat":
            require(selected[a["seq"]]==[a["y"],b["y"]],"same-arm nondeterminism")
    require(results["original"]["calls"]==results["repeat"]["calls"],"repeat mismatch")
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument("events",type=Path)
    p.add_argument("--control",type=Path)
    p.add_argument("--candidate",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    doc=routes(a.events)
    if a.control or a.candidate:
        require(a.control and a.candidate,"both arms required")
        doc["comparison"]=compare(doc["events_sha"],a.control,a.candidate)
    with a.out.open("x",encoding="utf8") as f:
        json.dump(doc,f,indent=2,allow_nan=False)
    print({i:[(v["rows"],v["head_rows"]) for v in q["steps"]] for i,q in doc["groups"].items()})
    print(doc.get("comparison"))


if __name__=="__main__":
    main()
