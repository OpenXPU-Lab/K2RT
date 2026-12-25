# SPDX-License-Identifier: Apache-2.0
"""Regrade independently pinned prompt results without decoding."""
import json
import re
import unicodedata
from pathlib import Path
import sys

from .integrity import require, sha, unique, digest, canon
from .gate import greedy, positive

TASKS = Path(__file__).resolve().parent
FAMILIES = {"minicpm": 130560, "tinyllama": 32000, "llama2": 32000}

def normalize(case, answer):
    if answer is None:
        return None
    answer = unicodedata.normalize("NFC", answer).strip().casefold()
    if case == "mixed-order":
        return ", ".join(word.strip() for word in re.split("[,，]", answer))
    return answer


LOCK = "604c154f34db443f7659eb7d012b870b9f44792dfa242d7022357db7074abb04"


def cases():
    data = (TASKS/"prompts-lock.json").read_bytes()
    require(sha(data)==LOCK,"prompt lock")
    items = json.loads(data,object_pairs_hook=unique)["cases"]
    result = {x["id"]:x for x in items}
    require(len(items)==len(result)==9,"case count")
    return result


def regrade(doc, candidate, eog):
    require(type(eog) is list and eog and len(eog)==len(set(eog)), "stop IDs")
    require(doc["schema"]=="main56-quality-result-v1" and
            doc["prompts_lock_sha256"]==LOCK,"schema")
    digest(doc["decoder_sha256"])
    cpu = doc["cpu_reference"]
    require(cpu!=candidate,"self comparison")
    fixed, pairs, identities, common = cases(), {}, {}, set()
    for r in doc["results"]:
        i = r["identity"]
        name,arm,family = i["case"],i["arm"],i["family"]
        profile = i["profile"]
        require((arm==cpu and profile=="cpu") or
                (arm!=cpu and profile in ("v7","graph")), "profile")
        require((name,arm) not in pairs, "duplicate")
        case = fixed[name]
        fixture = case["ids"][family]
        require(i["input_sha256"]==fixture["sha256"] and
                i["prompt_n"]==fixture["count"], "input")
        for field in ("model_sha256","engine_sha256","stack_sha256"):
            digest(i[field])
        digest(r["stdout_sha256"])
        require(positive(i["steps"]) and i["steps"]<=64 and positive(i["ctx"]) and
                (family!="llama2" or i["ctx"]==1024) and
                positive(i["batch"]) and i["batch"]<=512 and
                i["ctx"] in (512,1024) and i["prompt_n"]+i["steps"]<=i["ctx"], "shape")
        common.add((family,i["model_sha256"],i["steps"],i["batch"],i["ctx"]))
        identity = profile,i["engine_sha256"],i["stack_sha256"]
        require(identities.setdefault(arm,identity)==identity,"arm drift")
        ids = r["ids"]
        vocab = FAMILIES[family]
        require(type(ids) is list and len(ids)==i["steps"] and all(type(t) is int and 0<=t<vocab for t in ids),
                "token stream")
        end = next((j for j,t in enumerate(ids) if t in eog),None)
        committed = ids if end is None else ids[:end+1]
        require(canon([end,None if end is None else ids[end],committed])==
                canon([r["eog_position"],r["eog_id"],r["ids_before_or_at_eog"]]),"EOG")
        answer = normalize(name,r["text"])
        passed = answer in case["answers"]
        require(passed is r["pass"] and answer==r["normalized"],"grading drift")
        pairs[name,arm] = committed,passed
    require(len(common)==1 and {candidate,cpu}<=identities.keys() and
            len(identities) in (2,3) and len(pairs)==9*len(identities), "matrix")
    family,_,steps,_,_ = next(iter(common))
    output = {}
    for name in fixed:
        ref,base = pairs[name,cpu]
        ids,ok = pairs[name,candidate]
        require(ids!=ref or base==ok, "inconsistent decoding")
        output[name] = dict(cpu_correct=base, correct=ok,
                            **greedy(ref,ids,FAMILIES[family],eog,steps))
    return dict(cases=output, strict_correct=sum(x["correct"] for x in output.values()),
                regressions=[k for k,v in output.items() if v["cpu_correct"] and not v["correct"]],
                exact=all(x["exact"] for x in output.values()),deploy=False)


if __name__=="__main__":
    try:
        _,path,pin,arm,stop = sys.argv
        data = Path(path).read_bytes()
        require(sha(data)==pin,"independent result pin")
        result = regrade(json.loads(data,object_pairs_hook=unique),arm,json.loads(stop))
        print(canon(result))
        sys.exit(0 if result["exact"] and result["strict_correct"]==9 else 2)
    except (ValueError,KeyError,TypeError,AttributeError,OSError,OverflowError) as e:
        print("HOLD",e,file=sys.stderr)
        sys.exit(1)
