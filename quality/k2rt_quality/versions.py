# SPDX-License-Identifier: Apache-2.0
"""Version identity and evidence prefilter for one WikiText block. No price or release."""
from pathlib import Path
from itertools import combinations
import sys

from .integrity import canon, sha, require, digest
from .block import P


NAMES=("community","main54","current","fast")
COMMON={"model","tokenizer","ids","history","hardware","vocab","hidden_width","sequence","chunk"}
ARM={"source","build","route","order","calls"}


def seal(x):
    return sha(canon(x).encode())


def validate_scope(s):
    require(set(s)==COMMON,"scope")
    for k in COMMON-{"vocab","hidden_width","chunk"}:
        digest(s[k])
    tag=next((t for t in ("m","t") if P.MODELS[t][1]==s["model"]),None)
    require(tag is not None,"unbound model")
    _,_,seq,n,v,*_=P.MODELS[tag]
    require(s["sequence"]==seq and type(s["chunk"]) is int and 0<=s["chunk"]<n//512 and
            canon([s["vocab"],s["hidden_width"]])==canon([v,2048]),"geometry")


def validate_arm(a):
    require(set(a)==ARM,"arm")
    for k in ("source","build","route"):
        digest(a[k])
    if a["order"] is not None:
        digest(a["order"])
    at=0
    require(type(a["calls"]) is list,"calls")
    for call in a["calls"]:
        start,m,mask,projection=call
        require(type(call) is list and type(start) is type(m) is int and start==at and
                1<=m<=512-at,"submitted positions")
        require(mask==sha(bytes([1])*m),"full output mask")
        digest(projection)
        at+=m
    require(at==512,"coverage")


def inspect(plan,observed,approved):
    """approved comes from an independent reviewer, outside the nomination and result."""
    out=dict(columns={k:dict(status="missing") for k in NAMES},pairs={},
             candidate_exact=False,deploy=False,price=None,reasons=[])
    try:
        key=seal(plan)
        require(set(plan)=={"scope","arms"} and key==approved["plan"],"plan commitment")
        scope=plan["scope"]
        validate_scope(scope)
        require(set(plan["arms"])==set(NAMES) and set(observed)<=set(NAMES)
                and set(approved["runs"])<=set(NAMES),"version fields")
        seen=set()
        for k in NAMES:
            a=plan["arms"][k]
            if a is None:
                require(k not in observed,"unplanned version")
                continue
            validate_arm(a)
            if k not in observed:
                continue
            r=observed[k]
            require(seal(r)==approved["runs"][k],"unreviewed result")
            require(set(r)=={"plan","name","scope","actual","run","receipt","scores","hidden",
                "score_words","hidden_words","closed","synchronized","finite","failures","fallback"},
                "result fields")
            require(r["plan"]==key and r["name"]==k and canon(r["scope"])==canon(scope)
                    and canon(r["actual"])==canon(a),"execution drift")
            for field in ("run","receipt","scores","hidden"):
                digest(r[field])
            for field in ("run","receipt"):
                require((field,r[field]) not in seen,"duplicate evidence")
                seen.add((field,r[field]))
            require(canon([r["score_words"],r["hidden_words"],r["failures"],r["fallback"],
                    r["closed"],r["synchronized"],r["finite"]])==
                    canon([512*scope["vocab"],512*2048,0,False,True,True,True]),"incomplete execution")
            out["columns"][k]=dict(status="reviewed",source=a["source"],build=a["build"],
                route=a["route"],order=a["order"],calls=seal(a["calls"]),run=r["run"])
        for x,y in combinations(NAMES,2):
            if x not in observed or y not in observed:
                continue
            a,b=observed[x],observed[y]
            u,v=a["actual"],b["actual"]
            matched=u["calls"]==v["calls"]
            same_order=u["order"] is not None and u["order"]==v["order"]
            out["pairs"][x+"_"+y]=dict(same_calls=matched,same_order=same_order,
                scores_equal=a["scores"]==b["scores"],hidden_equal=a["hidden"]==b["hidden"],
                endpoint_only=not (matched and same_order))
        if set(observed)!=set(NAMES):
            out["reasons"].append("incomplete version table")
        else:
            x,y=(observed[k]["actual"] for k in ("current","fast"))
            if (x["build"],x["route"])==(y["build"],y["route"]):
                out["reasons"].append("no candidate contrast")
            edge=out["pairs"]["current_fast"]
            if edge["endpoint_only"] or not edge["scores_equal"] or not edge["hidden_equal"]:
                out["reasons"].append("unmatched or changed candidate")
        out["candidate_exact"]=not out["reasons"]
    except (ValueError,KeyError,TypeError,AttributeError,OverflowError,RecursionError):
        out["reasons"].append("invalid or unreviewed evidence")
    return out
