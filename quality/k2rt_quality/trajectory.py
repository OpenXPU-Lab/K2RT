# SPDX-License-Identifier: Apache-2.0
"""Two private Stack generation folders, verified before or after vector retirement."""
import math
from pathlib import Path
import struct
import sys

from .adapter import Rows
from .generation import ARMS, paired
from .gate import greedy
from .integrity import canon, digest, document, require, sha
from .natural import inputs, pinned


def owner_modules():
    # Resolve a trusted production dependency only, never a path supplied by evidence.
    folder = Path(__file__).resolve().parents[2]/"frameworks"/"ggml"/"model"
    require((folder/"model_generation.py").is_file(), "missing GGML model package")
    sys.path.insert(0,str(folder))
    try:
        import model_generation
        import model_evidence
        require(Path(model_generation.__file__).resolve()==folder/"model_generation.py",
                "wrong model package")
        require(Path(model_evidence.__file__).resolve()==folder/"model_evidence.py",
                "wrong evidence package")
        return model_generation,model_evidence
    finally:
        sys.path.pop(0)


def lineage(folder,key,arm,check):
    pins = document(folder/"pins.json",key)
    require(set(pins)=={"arm","model","input","end","steps","natural","identity",
                       "plan","receipt","scores","hidden"} and pins["arm"]==arm, "arm fields")
    for k in pins.keys()-{"arm"}:
        digest(pins[k])
    p = document(folder/"natural.json",pins["natural"])
    inputs(folder,p,pins["end"])
    receipt = document(folder/"receipt.json",pins["receipt"])
    plan = receipt["plan"]
    require(pins["plan"]==sha(canon(plan).encode()) and p["prompt"]==pins["input"] and
            p[arm]==pins["identity"] and canon([p["prefix"],p["vocab"],p["limit"]])==
            canon([plan["prefix"],plan["source"]["vocab"],plan["limit"]]), "policy binding")
    trace = pinned(folder/"steps.i32",pins["steps"],16*p["limit"])
    require(len(trace)%16==0, "partial step")
    steps = list(struct.iter_unpack("<4i",trace))
    stop = check(receipt,pins,plan,p["eog"],steps)
    require(not any(receipt["paths"]), "unexpected provider path")
    record = dict(actual=p[arm],plan=pins["natural"],closed=True,teacher=False,
                  scores=pins["scores"],stop=stop,
                  steps=[[i,pos,None if j==0 else fed,t] for j,(i,pos,fed,t) in enumerate(steps)])
    return pins,p,record


def review(folders,keys,*,evidence=None,check=None):
    """After retirement, replay only committed decisions, events and row equality."""
    if check is None:
        check = owner_modules()[0].check_receipt
    require(set(folders)==set(keys)==set(ARMS), "two arms")
    pins,records = {},{}
    for arm in ARMS:
        pins[arm],p,records[arm] = lineage(folders[arm],keys[arm],arm,check)
    a,b = (pins[k] for k in ARMS)
    require(all(a[k]==b[k] for k in ("model","natural","input","end")), "different run contracts")
    decisions = [[s[-1] for s in records[k]["steps"]] for k in ARMS]
    outcome = greedy(*decisions,p["vocab"],p["eog"],p["limit"])
    shared = len(decisions[0]) if outcome["exact"] else outcome["first_difference"]+1
    if evidence is None:
        hidden,scores = {},{k:[] for k in ARMS}
        for k in ARMS:
            with (folders[k]/"hidden.f32").open("rb") as f:
                data = Rows(f,2048,pins[k]["hidden"])
                hidden[k] = [data.take() for _ in records[k]["steps"]]
                data.finish()
        measured = paired(p,records,a["natural"],sha(canon(keys).encode()),
                          [folders[k]/"scores.f32" for k in ARMS],score_hashes=scores)
        pairs = measured["shared_rows"]
    else:
        hidden,scores,pairs = (evidence[k] for k in ("hidden","scores","shared_rows"))
    for field,table in (("hidden",hidden),("scores",scores)):
        require(set(table)==set(ARMS), "inventory arms")
        for k in ARMS:
            require(type(table[k]) is list and len(table[k])==len(records[k]["steps"]), "extent")
            for key in table[k]:
                digest(key)
        require((a[field]==b[field])==(table["reference"]==table["candidate"]), "table consistency")
    require(type(pairs) is list and len(pairs)==shared, "shared coverage")
    for i,item in enumerate(pairs):
        same = scores["reference"][i]==scores["candidate"][i]
        top = decisions[0][i]==decisions[1][i]
        require(set(item)=={"step","equal_words","same_top1","kl","linf","rmse"} and
                type(item["step"]) is int and item["step"]==i and item["equal_words"] is same
                and item["same_top1"] is top and (not same or top), "shared step")
        for key in ("kl","linf","rmse"):
            x = item[key]
            require(type(x) is float and math.isfinite(x) and x>=0 and (not same or x==0),
                    "shared metric")
    def first(table):
        return next((i for i in range(shared) if table["reference"][i]!=table["candidate"][i]),None)
    summary = dict(outcome,shared=shared,first_hidden=first(hidden),first_scores=first(scores),
                   stop=[records[k]["stop"] for k in ARMS],lengths=list(map(len,decisions)),
                   physical_kv_verified=False,deploy=False,price=None)
    result = dict(schema="private.greedy.v1",arms=keys,hidden=hidden,scores=scores,
                  shared_rows=pairs,summary=summary)
    if evidence is not None:
        require(canon(evidence)==canon(result), "generation evidence")
    return result
