# SPDX-License-Identifier: Apache-2.0
"""Verify a controller-cleared matrix75 stdout without disclosing any logits or IDs."""
from itertools import combinations,permutations
from pathlib import Path
import math
import sys

from .block import MODES,aggregate,document,subset,P
from .integrity import require, canon, digest


def bounded(a,b):
    # Only a roundoff envelope on inequalities derived from printed doubles.
    require(a<=b or math.isclose(a,b,rel_tol=5e-13,abs_tol=5e-14),"inconsistent bound")


def point(r,c,i,v):
    subset(r,dict(position=i,global_target=c*512+i+1))
    keys=("reference_nll","candidate_nll","kl","signed_nll","linf","rmse")
    require(set(r)==set(keys)|{"position","global_target","hits","exact","top1_equal"},"row fields")
    require(all(type(r[k]) in (int,float) and math.isfinite(r[k]) for k in keys),"numeric fields")
    require(type(r["hits"]) is list and len(r["hits"])==2 and
            all(type(x) is bool for x in [*r["hits"],r["exact"],r["top1_equal"]]),"flags")
    x,y,k,d,a,s=[r[t] for t in keys]
    require(min(x,y,k,a,s)>=0,"negative metric")
    bounded(max(k,abs(d)),2*a)
    bounded(s,a)
    bounded(a,s*math.sqrt(v))
    bounded(abs(math.fsum((x,d,-y))),16*math.ulp(max(1.,x,y,abs(d),a)))
    if r["exact"]:
        require(a==0,"exact byte contradiction")
    if a==0:
        require(s==k==d==0 and x==y and r["top1_equal"],"equal logits")
    if any(r["hits"]):
        require(r["top1_equal"]==all(r["hits"]),"winner conflict")
    for hit,nll in zip(r["hits"],(x,y)):
        if hit:
            bounded(nll,math.log(v))
        else:
            bounded(math.log(2),nll)


def review(d,key,tag,chunk):
    digest(key)
    require(tag in ("m","t") and type(chunk) is int,"scope")
    _,model,seq,n,v,*_=P.MODELS[tag]
    require(0<=chunk<n//512,"chunk")
    subset(d,dict(plan=key,chunk=chunk,complete_corpus=False,historical_identity=False,
                  price=None,deploy=False))
    require(set(d)=={"plan","chunk","complete_corpus","historical_identity","price","deploy","pairs"},
            "report fields")
    pairs=d["pairs"]
    edges={(x,y):x+"_"+y for x,y in combinations(MODES,2)}
    require(set(pairs)==set(edges.values()),"matrix coverage")
    summary={}
    for (x,y),name in edges.items():
        a=pairs[name]
        require(set(a)=={"rows","changed","first","points","standard"},"pair fields")
        start=256 if x=="MASK" else 0
        pts=a["points"]
        require(type(pts) is list and len(pts)==255 and type(a["rows"]) is int
                and a["rows"]==512-start,"extent")
        for i,r in enumerate(pts,256):
            point(r,chunk,i,v)
        expected=aggregate(pts)
        supplied=a["standard"]
        # Host exp/sqrt may differ in the final bits across standard libraries.
        for x,y in zip(expected["ppl"]+[expected["rmse"]],
                       supplied["ppl"]+[supplied["rmse"]],strict=True):
            require(x is y is None or (type(y) is float and x is not None and
                    math.isfinite(y) and abs(x-y)<=2*math.ulp(x)),"derived metric")
        require(canon(dict(expected,ppl=supplied["ppl"],rmse=supplied["rmse"]))==
                canon(supplied),"reduction")
        count,first=a["changed"],a["first"]
        require(type(count) is int and 0<=count<=a["rows"],"change count")
        delta=[r["position"] for r in pts if not r["exact"]]
        if count==0:
            require(not delta and first is None,"unexpected first")
        else:
            require(type(first) is int and start<=first<512,"first position")
            unknown=max(0,256-first)+1
            require(len(delta)+int(first<256 or first==511)<=count<=len(delta)+unknown,"change extent")
            require((not delta or first<=delta[0]) and
                    (first<256 or first==511 or first in delta),"first contradiction")
        summary[name]=dict(a["standard"],changed=count,first=first,changed_scored=len(delta))
    for i in range(255):
        labels={}
        graph={}
        for (x,y),name in edges.items():
            r=pairs[name]["points"][i]
            graph[x,y]=graph[y,x]=r
            for arm,nll,hit in zip((x,y),(r["reference_nll"],r["candidate_nll"]),r["hits"]):
                require(labels.setdefault(arm,(nll,hit))==(nll,hit),"shared arm conflict")
        for x,y,z in permutations(MODES,3):
            a,b,c=graph[x,y],graph[y,z],graph[x,z]
            for field in ("exact","top1_equal"):
                require(not (a[field] and b[field]) or c[field],"nontransitive equality")
            for field in ("linf","rmse"):
                bounded(c[field],a[field]+b[field])
    return dict(plan=key,declared_model=model,declared_sequence=seq,chunk=chunk,pairs=summary,
                raw_verified=False,complete_corpus=False,price=None,deploy=False)


if __name__=="__main__":
    try:
        _,path,pin,key,tag,c=sys.argv
        print(canon(review(document(Path(path),pin),key,tag,int(c))))
    except (ValueError,TypeError,OSError,KeyError,AttributeError,IndexError,OverflowError,RecursionError):
        print("HOLD: inconsistent matrix witness",file=sys.stderr)
        sys.exit(1)
