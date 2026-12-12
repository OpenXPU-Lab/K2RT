"""Chain each raw replay receipt to the operator, input and model bytes in a capture."""
import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path
from audit_capture import require, routes
from fixed_batch import dump

PROVIDERS={
    "control":"bb481d8bd9b58d1a0fd431bf66375266e3640161f3a6543e2813c6388e3c2196",
    "k2rt":"51932739b76fbf1e643362c91d4f44f5a070d224e9d25d250e915a217d0184d7"
}


def labels(row):
    yield "original"
    yield "repeat"
    if int(row["phase"]) in (3,4,5) and int(row["m"])>1:
        yield "last-alone"
        if row["op"]=="F" and int(row["n"]) in (2560,12288,130560):
            yield "reverse"


def trace_valid(rows):
    weights={}
    uses={}
    count=0
    for r in rows:
        require(r["keep"] in ("0","1"),"invalid keep")
        if r["keep"]=="1":
            a,b,m,n,k=(int(r[u]) for u in ("id","second","m","n","k"))
            if r["op"]=="W":
                weights[a]=dict(kind="weight",id=a,n=n,k=k,sha=r["x_sha256"],max_sha=r["y_sha256"])
                count+=n*(k+4)
            else:
                require(a in weights and (not b or b in weights),"unmatched model bytes")
                uses[(r["op"],a,b,m)]=True
                count+=2*m*(k+(k if b else n))
        require(count==int(r["saved_bytes"]) and count<=430<<20,"invalid capture size")
    require(list(weights)==[2,3,4,5,170],"incomplete effective projection families")
    for a in (2,3,4,5,170):
        require(("F",a,0,8) in uses or a in (4,5),"missing batch 8")
        require(any(v[1]==a and v[0]=="F" for v in uses),"missing linear")
    for m in (1,8):
        require(("G",4,5,m) in uses,"missing fused MLP")
    return weights


def receipts(path,arm,identity,rows,weights):
    data=path.read_bytes()
    records=[json.loads(line) for line in data.splitlines() if line.strip()]
    chosen=[r for r in rows if r["keep"]=="1"]
    require(records[0]==dict(kind="validated",artifacts=len(chosen),events=identity),"bad validation")
    require(records[1]==dict(kind="session",arm=arm,provider=PROVIDERS[arm],events=identity,
                             pd=1,context=[4,1,4],mock=False),"wrong provider or device")
    require(records[2:7]==list(weights.values()),"weight mismatch")
    order=[(r,label) for r in chosen if r["op"]!="W" for label in labels(r)]
    require(records[-1]==dict(kind="closed",calls=len(order),arm=arm) and len(records)==8+len(order),
            "incomplete replay")
    results=records[7:-1]
    for (r,label),row in zip(order,results):
        require(row["label"]==label and row["kind"]=="call","unexpected call")
        require(all(int(r[k])==row[k] for k in ("seq","phase","second","n","k")) and
                row["op"]==r["op"] and row["weight"]==int(r["id"]),"changed dispatch")
        m=1 if label=="last-alone" else int(r["m"])
        n=row["k"] if row["op"]=="G" else row["n"]
        require(row["m"]==m and len(row["row_sha"])==len(row["row_diff"])==m,"changed shape")
        for sha in [row["x"],row["y"],row["expected"],*row["row_sha"]]:
            require(re.fullmatch("[0-9a-f]{64}",sha),"invalid digest")
        if label in ("original","repeat"):
            require((row["x"],row["expected"])==(r["x_sha256"],r["y_sha256"]),"changed sample")
        diff=row["word_diff"]
        require(all(0<=v<=n for v in row["row_diff"]) and sum(row["row_diff"])==diff and
                (diff==0)==(row["expected"]==row["y"])==(row["first"] is None) and
                math.isfinite(row["max_abs"]) and row["max_abs"]>=0,"difference accounting")
    return hashlib.sha256(data).hexdigest(),results


def evaluate(path,c,t):
    trace=routes(path)
    with path.open(encoding="ascii") as f:
        rows=list(csv.DictReader(f,delimiter="\t"))
    weights=trace_valid(rows)
    control,trial=(receipts(p,name,trace["events_sha"],rows,weights)
                   for p,name in ((c,"control"),(t,"k2rt")))
    summary={}
    detail=[]
    original={}
    for a,b in zip(control[1],trial[1]):
        label=a["label"]
        require(a["x"]==b["x"] and a["expected"]==b["expected"],"different replay bytes")
        j=a["seq"]
        if label=="original":
            original[j]=[a,b]
        if label=="repeat":
            for o,q in zip(original[j],(a,b)):
                require(o["y"]==q["y"],"nondeterministic same input")
        if label=="last-alone" and original[j][0]["expected"]==original[j][0]["y"]:
            require(a["expected"]==original[j][0]["row_sha"][-1],"wrong companion control")
        key="MLP" if a["op"]=="G" else {2:"QKV",3:"O",4:"gate+up",5:"down",170:"head"}[a["weight"]]
        s=summary.setdefault(label,{}).setdefault(key,dict(calls=0,words=0,ms=[],
                control_different_words=0,k2rt_different_words=0,different_calls=0))
        s["calls"]+=1
        s["words"]+=a["m"]*(a["k"] if a["op"]=="G" else a["n"])
        s["ms"].append(a["m"])
        s["control_different_words"]+=a["word_diff"]
        s["k2rt_different_words"]+=b["word_diff"]
        s["different_calls"]+=a["y"]!=b["y"]
        if a["word_diff"] or b["word_diff"]:
            detail.append(dict(seq=j,key=key,phase=a["phase"],m=a["m"],label=label,
                  control=a["word_diff"],k2rt=b["word_diff"],cross=a["y"]!=b["y"],
                  first_control=a["first"],first_k2rt=b["first"]))
    return dict(trace=trace["events_sha"],control=control[0],k2rt=trial[0],
                calls=len(trial[1]),summary=summary,detail=detail)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("events","control","candidate"):p.add_argument(name,type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    d=evaluate(a.events,a.control,a.candidate)
    dump(a.out,d)
    print(json.dumps(d["summary"],indent=2))
    if any(r["cross"] or r["label"] in ("original","repeat") for r in d["detail"]):raise SystemExit(1)
