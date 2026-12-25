# SPDX-License-Identifier: Apache-2.0
"""Controlled 512 ALL comparisons of four implementations. No policy or timing grants."""
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path
import hashlib
import sys

from .contracts import MINI
from .metrics import row
from .integrity import require, digest
from .block import inputs,P
from .versions import NAMES,seal,inspect
from .accelerated import scan


def count(x):
    require(type(x) is int and x>=0,"count")
    return x


def dispatch(entry):
    # Counts in the lifecycle use the same unit (logical opportunities).
    # Driver commands and physical counters are separate, with no conversion implied.
    require(set(entry)=={"qualified","submitted","completed","exited","fallback",
                         "reason","commands","device","journal"},"dispatch fields")
    digest(entry["journal"])
    eligible,sent,done,exited,back=[count(entry[k]) for k in
        ("qualified","submitted","completed","exited","fallback")]
    require(eligible>=sent>=done>=exited and back<=eligible,"dispatch order")
    require((entry["reason"] is None if back==0 else
            type(entry["reason"]) is str and bool(entry["reason"].strip())),"fallback reason")
    sw=entry["commands"]
    require(set(sw)=={"calls","waits","receipt"},"software")
    digest(sw["receipt"])
    count(sw["calls"])
    count(sw["waits"])
    hw=entry["device"]
    hit=None
    if hw is not None:
        require(set(hw)=={"observed_hits","counter","receipt"},"device")
        for k in ("counter","receipt"):
            digest(hw[k])
        require(hw["receipt"]!=sw["receipt"],"software is not hardware evidence")
        hit=count(hw["observed_hits"])
        require(hit<=sent,"unsubmitted hit")
    return dict(qualified=eligible,submitted=sent,completed=done,exited=exited,
        fallback=back,reason=entry["reason"],commands=sw,device=hw,
        observed_hits=hit,closed=sent==done==exited,
        exercised=hit is not None and hit>0 and sent==done==exited and back==0)


def mechanisms(plan,observed,records,approved):
    scope=approved["mechanisms"]
    require(type(scope) is list and len(scope)>0 and all(type(k) is str and k.strip()
            for k in scope) and len(set(scope))==len(scope),"mechanism scope")
    require(set(records)==set(observed)==set(approved["records"]),"execution coverage")
    columns={}
    for name,a in observed.items():
        r=records[name]
        require(seal(r)==approved["records"][name] and set(r)=={"run","receipt","route","env",
            "image","weights","timing","mechanisms","owner"},"independent runtime review")
        require((r["run"],r["receipt"],r["route"])==
                (a["run"],a["receipt"],plan["arms"][name]["route"]),"receipt mismatch")
        for k in ("env","image","weights","owner"):
            digest(r[k])
        require(r["timing"] in ("diagnostic","latency","throughput"),"timing mode")
        require(set(r["mechanisms"])==set(scope),"missing mechanism")
        facts={k:None if e is None else dispatch(e) for k,e in r["mechanisms"].items()}
        columns[name]=dict(env=r["env"],image=r["image"],weights=r["weights"],owner=r["owner"],
                           timing=r["timing"],mechanisms=facts)
    return columns


def hidden(root,observed):
    first={x+"_"+y:None for x,y in combinations(NAMES,2)}
    with ExitStack() as stack:
        files={}
        for k in NAMES:
            path=root/k/"hidden.f32"
            require(path.is_file() and not path.is_symlink(),"hidden file")
            files[k]=stack.enter_context(path.open("rb")),hashlib.sha256()
        for i in range(512):
            data={}
            for k,(f,h) in files.items():
                z=f.read(8192)
                require(len(z)==8192,"hidden length")
                row(z)
                h.update(z)
                data[k]=z
            for x,y in combinations(NAMES,2):
                key=x+"_"+y
                if first[key] is None and data[x]!=data[y]:
                    first[key]=i
        for k,(f,h) in files.items():
            require(not f.read(1) and h.hexdigest()==observed[k]["hidden"],"hidden digest")
    return first


def compare_versions(root,plan,observed,records,approved,kernel):
    """Controller supplies pre-reviewed bindings, never nomination-derived approval."""
    gate=inspect(plan,observed,approved)
    require(set(gate["reasons"])<={"incomplete version table","no candidate contrast",
                                   "unmatched or changed candidate"},"identity hold")
    facts=mechanisms(plan,observed,records,approved)
    result=dict(gate=gate,dispatch=facts,raw_verified=False,price=None,deploy=False,
                target_observed_exact=False,complete_corpus=False)
    if set(observed)!=set(NAMES):
        return result
    s=plan["scope"]
    tag=next(t for t in ("m","t") if s["model"]==P.MODELS[t][1])
    bos=P.MODELS[tag][5]
    p=dict(s,schema="block.compare.v1",tag=tag,corpus=MINI["corpus"],input=s["ids"],
           contract=approved["plan"],vocab_receipt=approved["vocab_receipt"],
           bos_id=approved["bos_id"],add_bos=bos)
    _,ids=inputs(root,p)
    first=hidden(root,observed)
    with ExitStack() as stack:
        readers={}
        for k in NAMES:
            path=root/k/"scores.f32"
            require(path.is_file() and not path.is_symlink(),"score file")
            readers[k]=(stack.enter_context(path.open("rb")),hashlib.sha256(),0,observed[k]["scores"])
        pairs,detail=scan(readers,ids,s["vocab"],s["chunk"],kernel,names=NAMES)
    for key,stats in pairs.items():
        edge=gate["pairs"][key]
        require(edge["scores_equal"]==(stats["changed"]==0) and
                edge["hidden_equal"]==(first[key] is None),"raw comparison")
        edge.update(first_hidden=first[key],first_score=stats["first"],changed=stats["changed"],
                    standard=stats["standard"],mean_tv=detail[key]["mean_tv"],
                    max_tv=detail[key]["max_tv"],max_tv_position=detail[key]["max_tv_position"])
    target=approved["target"]
    require(target in approved["mechanisms"],"target")
    fast=facts["fast"]["mechanisms"][target]
    control=facts["current"]["mechanisms"][target]
    closed=all(m["closed"] and not m["fallback"] for f in facts.values()
               for m in f["mechanisms"].values() if m is not None)
    result.update(raw_verified=True,private=detail,points={k:v["points"] for k,v in pairs.items()},
        target_observed_exact=bool(gate["candidate_exact"] and fast and fast["exercised"] and
            control and control["submitted"]==0 and control["observed_hits"]==0 and closed and
            facts["current"]["timing"]==facts["fast"]["timing"]=="diagnostic" and
            facts["current"]["owner"]!=facts["fast"]["owner"]))
    return result
