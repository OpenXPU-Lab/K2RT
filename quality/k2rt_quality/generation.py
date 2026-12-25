# SPDX-License-Identifier: Apache-2.0
"""Replay whole-vocabulary score streams and compare only shared contexts."""
from pathlib import Path
from itertools import zip_longest
import hashlib
import json
import sys

from .metrics import compare, row
from .integrity import canon, digest, require, sha, unique
from .gate import greedy,positive

ARMS=("reference","candidate")


def contract(p):
    require(set(p)=={"schema","prefix","prompt","tokenizer","format","policy","vocab",
                     "capacity","limit","eog",*ARMS} and p["schema"]=="natural.v1" and
            p["format"] in ("raw","chat") and p["policy"]=="greedy-lowest-id","schema")
    require(all(positive(p[k]) for k in ("prefix","vocab","capacity","limit")) and
            2<=p["vocab"]<=262144 and p["prefix"]+p["limit"]-1<=p["capacity"],"extent")
    for k in ("prompt","tokenizer",*ARMS):
        digest(p[k])
    require(p["candidate"]!=p["reference"],"arm identity")
    stops=p["eog"]
    require(type(stops) is list and stops and all(type(t) is int and 0<=t<p["vocab"] for t in stops)
            and stops==sorted(set(stops)),"EOG")


def verified(fp,p,arm,receipt,plan_sha):
    require(set(receipt)=={"actual","plan","closed","teacher","scores","steps","stop"} and
            receipt["actual"]==p[arm] and receipt["plan"]==plan_sha and
            receipt["closed"] is True and receipt["teacher"] is False,"receipt")
    steps=receipt["steps"]
    require(type(steps) is list and 1<=len(steps)<=p["limit"],"steps")
    h=hashlib.sha256()
    previous=None
    for i,event in enumerate(steps):
        require(previous not in p["eog"],"post EOG")
        data=fp.read(4*p["vocab"])
        require(len(data)==4*p["vocab"],"short scores")
        h.update(data)
        logits=row(data)
        token=logits.index(max(logits))
        require(canon(event)==canon([i,p["prefix"]-1+i,previous,token]),f"step {i}")
        previous=token
        yield token,logits,data
    stop="eog" if previous in p["eog"] else "limit"
    require(receipt["stop"]==stop and (stop=="eog" or len(steps)==p["limit"]),"stop")
    require(not fp.read(1) and h.hexdigest()==receipt["scores"],"score identity")


def replay(root,plan_pin,receipt_pin):
    def load(name,pin):
        raw=(root/name).read_bytes()
        require(sha(raw)==pin,name)
        return json.loads(raw,object_pairs_hook=unique)
    p=load("natural.json",plan_pin)
    contract(p)
    r=load("generation.json",receipt_pin)
    require(set(r)==set(ARMS),"arms")
    return paired(p,r,plan_pin,receipt_pin,[root/(k+".f32") for k in ARMS])


def paired(p,r,plan_pin,receipt_pin,paths,*,score_hashes=None):
    contract(p)
    require(set(r)==set(ARMS) and len(paths)==2,"arms")
    ids=[[],[]]
    shared=True
    pairs=[]
    with paths[0].open("rb") as a,paths[1].open("rb") as b:
        streams=[verified(f,p,k,r[k],plan_pin) for f,k in zip((a,b),ARMS)]
        for i,(x,y) in enumerate(zip_longest(*streams)):
            for j,arm in enumerate((x,y)):
                if arm is not None:
                    ids[j].append(arm[0])
                    if score_hashes is not None:
                        score_hashes[ARMS[j]].append(sha(arm[2]))
            if shared:
                require(x is not None and y is not None,"premature stop")
                # The CPU choice is a diagnostic label, not an external gold token.
                m=compare(x[1],y[1],x[0])
                pairs.append(dict(step=i,kl=m["kl"],same_top1=m["top1_equal"],
                                  equal_words=x[2]==y[2],linf=m["linf"],rmse=m["rmse"]))
                shared=x[0]==y[0]
    result=greedy(*ids,p["vocab"],p["eog"],p["limit"])
    return dict(**result,plan=plan_pin,receipt=receipt_pin,compared=len(pairs),shared_rows=pairs,
                exact_scores=result["exact"] and all(x["equal_words"] for x in pairs),
                stop=[r[k]["stop"] for k in ARMS],generated_lengths=list(map(len,ids)),deploy=False)


if __name__=="__main__":
    try:
        _,folder,plan,receipt=sys.argv
        result=replay(Path(folder),plan,receipt)
        print(canon(result))
        sys.exit(0 if result["exact_scores"] else 2)
    except (KeyError,TypeError,ValueError,OverflowError,OSError) as e:
        print("HOLD",e,file=sys.stderr)
        sys.exit(1)
