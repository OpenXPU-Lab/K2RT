"""Compare two independently captured offline runs. Never uses ordered HTTP as a batching guarantee."""
import argparse
import csv
import json
from pathlib import Path
from audit_capture import require, routes


def audit(root):
    path=root/"events/events.tsv"
    doc=routes(path)
    require(doc["kept"]==0 and doc["events_sha"]==json.loads((root/"locked/routes.json").read_bytes())["events_sha"],
            "wrong trace identity")
    seq=[]
    weights={}
    with path.open(encoding="ascii") as f:
        for r in csv.DictReader(f,delimiter="\t"):
            if r["op"]=="W":
                weights[r["id"]]=[r[k] for k in ("n","k","x_sha256","y_sha256")]
            elif int(r["phase"]):
                seq.append(r)
    responses=[]
    for i,label in enumerate(("single","eight-rows","same","mixed","reverse","single-zh"),1):
        j=json.loads((root/"locked"/(label+".json")).read_bytes())
        require(j["phase"]==i,"incorrect phase")
        m=len(j["choices"])
        require(m==doc["groups"][i]["requests"],"missing prompt")
        for h,r in enumerate(j["choices"]):
            require(r["index"]==h and len(r["ids"])==4 and r["finish"]=="length","incomplete choice")
            responses.append((i,h,r["prompt"],r["ids"]))
        require([(s["rows"],s["head_rows"]) for s in doc["groups"][i]["steps"]]==
                [(doc["groups"][i]["prompt"],m)]+[(m,m)]*3,"not an atomic batch")
    unused={str(i):weights.pop(str(i)) for i in doc["unused"]}
    return weights,seq,responses,unused


def compare(a,b):
    wa,sa,ra,ua=audit(a)
    wb,sb,rb,ub=audit(b)
    require(wa==wb and len(wa)==169,"different weights or quantization")
    require(ua.keys()==ub.keys(),"different registration layout")
    require(len(sa)==len(sb) and len(ra)==len(rb),"different route or response counts")
    mismatch=[]
    for (phase,i,q,x),(other,j,t,y) in zip(ra,rb):
        require((phase,i,q)==(other,j,t),"different prompt")
        if x!=y:
            mismatch.append(dict(phase=phase,index=i,first=next(h for h in range(4) if x[h]!=y[h]),a=x,b=y))
    groups={i:dict(calls=0,fc=0,input_diff=0,output_diff=0,same_input_output_diff=0,first=None)
            for i in range(1,7)}
    for a,b in zip(sa,sb):
        keys=("phase","op","m","n","k","id","second")
        require(all(a[f]==b[f] for f in keys),"different effective dispatch")
        g=groups[int(a["phase"])]
        xi=a["x_sha256"]!=b["x_sha256"]
        yo=a["y_sha256"]!=b["y_sha256"]
        g["calls"]+=1
        g["fc"]+=1+(a["op"]=="G")
        g["input_diff"]+=int(xi)
        g["output_diff"]+=int(yo)
        g["same_input_output_diff"]+=int(yo and not xi)
        if (xi or yo) and g["first"] is None:
            g["first"]=dict(seq=[int(a["seq"]),int(b["seq"])],op=a["op"],id=a["id"],m=a["m"],
                            input_changed=xi,output_changed=yo)
    return dict(equal_weights=len(wa),unused=[ua,ub],choices=len(ra),tokens=4*len(ra),mismatch=mismatch,groups=groups,
                identical=not mismatch and all(g["input_diff"]==g["output_diff"]==0 for g in groups.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("control",type=Path)
    p.add_argument("candidate",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    d=compare(a.control,a.candidate)
    with a.out.open("x",encoding="utf8") as f: json.dump(d,f,indent=2)
    print(json.dumps(d))
    if not d["identical"]: raise SystemExit(1)
