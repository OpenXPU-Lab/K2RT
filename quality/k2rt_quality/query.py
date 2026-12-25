# SPDX-License-Identifier: Apache-2.0
"""Lockstep comparison of synchronized attention snapshots. No model access."""
import json
from pathlib import Path
import sys

from .integrity import canon, digest, require, sha, unique

FIELDS = ("q","k_visible","v_visible","mask","scores","maxima","denominators","pv")
CONTROL = ("model","prefix","layout","order","case")
AXES = ("layers","start","width","capacity","heads","kv_heads","dim","generation")
ARMS = ("reference","candidate")


def geometry(plan):
    require(set(plan)==set(CONTROL+AXES+ARMS), "plan schema")
    for k in CONTROL+ARMS:
        digest(plan[k])
    require(plan["reference"]!=plan["candidate"], "arm identity")
    for k in AXES:
        require(type(plan[k]) is int and plan[k]>=int(k!="start"), k)
    require(plan["start"]+plan["width"]<=plan["capacity"],"context")
    require(plan["heads"]%plan["kv_heads"]==0,"GQA")
    return plan["heads"]//plan["kv_heads"]


def compare(plan, reference, candidate):
    group = geometry(plan)
    streams = iter(reference),iter(candidate)
    first = None
    changed = {k:0 for k in FIELDS}
    by_query = {}
    count = 0
    for layer in range(plan["layers"]):
        for pos in range(plan["start"],plan["start"]+plan["width"]):
            for head in range(plan["heads"]):
                location = [layer,pos,head]
                rows = []
                for stream in streams:
                    r = next(stream,None)
                    require(type(r) is dict and set(r)=={"coord","values","finite","ready"},
                            "missing or malformed row "+str(location))
                    expected = location+[head//group,0,pos+1,plan["generation"]]
                    require(canon(r["coord"])==canon(expected),"visibility or identity "+str(location))
                    require(r["finite"] is True and r["ready"] is True,"unfinished "+str(location))
                    values = r["values"]
                    require(type(values) is dict and set(values)==set(FIELDS),"tap coverage")
                    for value in values.values():
                        digest(value)
                    rows.append(values)
                differences = [k for k in FIELDS if rows[0][k]!=rows[1][k]]
                count += 1
                if differences:
                    for k in differences:
                        changed[k]+=1
                    key = str(layer)+"/"+str(pos)
                    by_query[key] = by_query.get(key,0)+1
                    if first is None:
                        first = dict(location=location,fields=differences,
                                     same_inputs=not set(differences).intersection(FIELDS[:4]))
    end = object()
    require(all(next(s,end) is end for s in streams),"extra row")
    return dict(rows=count,first_observed=first,changed=changed,
                changed_heads_by_layer_query=by_query,exact=first is None,deploy=False)


def verified(path, pin):
    with path.open("rb") as f:
        import hashlib
        h = hashlib.sha256()
        for line in f:
            h.update(line)
            yield json.loads(line,object_pairs_hook=unique)
        require(h.hexdigest()==pin,"stream digest")


def replay(root, plan_sha, receipt_sha):
    def read(name,pin):
        raw=(root/name).read_bytes()
        require(sha(raw)==pin,name)
        return json.loads(raw,object_pairs_hook=unique)
    p=read("query-plan.json",plan_sha)
    geometry(p)
    receipts=read("query-receipt.json",receipt_sha)
    require(type(receipts) is dict and set(receipts)==set(ARMS),"arms")
    streams=[]
    for arm in ARMS:
        r=receipts[arm]
        require(set(r)=={"plan","arm","payload","closed"} and r["plan"]==plan_sha
                and r["arm"]==p[arm] and r["closed"] is True,"receipt")
        digest(r["payload"])
        streams.append(verified(root/(arm+".jsonl"),r["payload"]))
    return dict(plan=plan_sha,receipt=receipt_sha,**compare(p,*streams))


if __name__=="__main__":
    try:
        _,root,plan,receipt=sys.argv
        result=replay(Path(root),plan,receipt)
        print(canon(result))
        sys.exit(0 if result["exact"] else 2)
    except (OSError,TypeError,ValueError,KeyError,OverflowError) as exc:
        print("HOLD",exc,file=sys.stderr)
        sys.exit(1)
