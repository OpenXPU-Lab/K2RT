# SPDX-License-Identifier: Apache-2.0
"""Paired, locked multiple-choice tasks. No text, decoder or model loading."""
from pathlib import Path
import json
import math
import sys

from .integrity import canon, digest, require, sha, unique

ARMS=("reference","candidate")


def integer(x):
    return type(x) is int and x>0


def grade(item, capture, rule):
    require(set(capture)=={"item","options"} and capture["item"]==sha(canon(item).encode()),
            "item binding")
    scores=[]
    for o,r in zip(item["options"],capture["options"],strict=True):
        require(type(o) is dict and set(o)=={"continuation","tokens","characters"} and
                integer(o["tokens"]) and integer(o["characters"]),"choice geometry")
        digest(o["continuation"])
        require(type(r) is dict and set(r)=={"continuation","nll"} and
                r["continuation"]==o["continuation"],"option binding")
        values=r["nll"]
        require(type(values) is list and len(values)==o["tokens"] and
                all(type(v) in (float,int) and math.isfinite(v) and v>=0 for v in values),
                "continuation NLL")
        score=math.fsum(values)/(1 if rule=="sum" else o[rule])
        require(math.isfinite(score),"score")
        scores.append(score)
    best=min(scores)
    pick=scores.index(best)
    gap=sorted(scores)[1]-best
    return dict(pick=pick,correct=pick==item["answer"],tie=gap==0,gap=gap)


def summary(rows):
    n=len(rows)
    counts={arm:sum(row[arm]["correct"] for row in rows) for arm in ARMS}
    return dict(total=n,correct=counts,accuracy={k:v/n for k,v in counts.items()},
                changed=sum(r["reference"]["pick"]!=r["candidate"]["pick"] for r in rows),
                regressed=sum(r["reference"]["correct"] and not r["candidate"]["correct"] for r in rows),
                improved=sum(r["candidate"]["correct"] and not r["reference"]["correct"] for r in rows),
                ties={k:sum(r[k]["tie"] for r in rows) for k in ARMS})


def score(plan,results,plan_pin):
    require(set(plan)=={"schema","dataset","split","format","tokenizer","protocol","rule",
                        "tie","items","reference","candidate"} and plan["schema"]=="choice.v1",
            "plan")
    for k in ("dataset","split","tokenizer","protocol",*ARMS):
        digest(plan[k])
    require(plan["format"] in ("raw","chat") and plan["tie"]=="lowest_index" and
            plan["rule"] in ("sum","tokens","characters") and plan["reference"]!=plan["candidate"],
            "policy")
    require(type(plan["items"]) is list and plan["items"] and set(results)==set(ARMS),"coverage")
    for arm in ARMS:
        doc=results[arm]
        require(set(doc)=={"plan","actual","closed","items"} and doc["plan"]==plan_pin and
                doc["actual"]==plan[arm] and doc["closed"] is True and
                type(doc["items"]) is list and len(doc["items"])==len(plan["items"]),"arm")
    seen=set()
    subjects={}
    rows=[]
    for i,item in enumerate(plan["items"]):
        require(type(item) is dict and set(item)=={"id","subject","prompt","options","answer"} and
                type(item["options"]) is list and len(item["options"])>=2 and
                type(item["answer"]) is int and 0<=item["answer"]<len(item["options"]),"question")
        for k in ("id","subject","prompt"):
            digest(item[k])
        require(item["id"] not in seen,"duplicate item")
        seen.add(item["id"])
        row={arm:grade(item,results[arm]["items"][i],plan["rule"]) for arm in ARMS}
        require(len({o["continuation"] for o in item["options"]})==len(item["options"]),
                "duplicate option")
        rows.append(row)
        subjects.setdefault(item["subject"],[]).append(row)
    groups={k:summary(v) for k,v in subjects.items()}
    overall=summary(rows)
    return dict(plan=plan_pin,format=plan["format"],rule=plan["rule"],micro=overall,
                macro={arm:math.fsum(r["accuracy"][arm] for r in groups.values())/len(groups)
                       for arm in ARMS},subjects=groups,
                regression_indices=[i for i,r in enumerate(rows)
                                    if r["reference"]["correct"] and not r["candidate"]["correct"]],
                changed_indices=[i for i,r in enumerate(rows) if r["reference"]["pick"]!=r["candidate"]["pick"]],
                deploy=False)


def replay(root,plan_pin,result_pin):
    def read(name,pin):
        data=(root/name).read_bytes()
        require(sha(data)==pin,name)
        return json.loads(data,object_pairs_hook=unique)
    return dict(receipt=result_pin,**score(read("choices.json",plan_pin),
                                          read("results.json",result_pin),plan_pin))


if __name__=="__main__":
    try:
        _,folder,pin,receipt=sys.argv
        r=replay(Path(folder),pin,receipt)
        print(canon(r))
        sys.exit(2 if r["changed_indices"] or any(r["micro"]["ties"].values()) else 0)
    except (ValueError,TypeError,KeyError,OverflowError,OSError,IndexError) as e:
        print("HOLD",e,file=sys.stderr)
        sys.exit(1)
