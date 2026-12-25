# SPDX-License-Identifier: Apache-2.0
"""Check exact query outputs across partitions, stale suffixes and repeated dispatch."""
from pathlib import Path
import json
import sys

from .integrity import canon, digest, require, sha, unique


def variants(plan):
    require(set(plan)=={"contract","start","rows","capacity","widths","repeats"},"plan schema")
    digest(plan["contract"])
    start,n,cap,repeats=(plan[k] for k in ("start","rows","capacity","repeats"))
    require(all(type(x) is int for x in (start,n,cap,repeats)) and
            0<=start and n>1 and start+n<=cap and repeats>=2,"geometry")
    widths=plan["widths"]
    require(type(widths) is list and len(widths)>=2 and widths[0]==1 and
            all(type(w) is int and 1<=w<=n for w in widths) and
            widths==sorted(set(widths)),"partition widths")
    for width in widths:
        for role in ("fresh","old_suffix","changed_tail","restored"):
            for repeat in range(repeats):
                yield width,role,repeat


def check(plan,records):
    serial={}
    observed=set()
    first=None
    changed=total=runs=0
    for (w,role,rep),rec in zip(variants(plan),records,strict=True):
        require(set(rec)=={"id","width","role","repeat","contract","closed","batches"} and
                canon([rec["width"],rec["role"],rec["repeat"]])==canon([w,role,rep]) and
                rec["contract"]==plan["contract"] and rec["closed"] is True,"run binding")
        digest(rec["id"])
        require(rec["id"] not in observed,"duplicate run")
        observed.add(rec["id"])
        start=plan["start"]
        stop=start+plan["rows"]
        require(type(rec["batches"]) is list,"batches")
        for at,b in zip(range(start,stop,w),rec["batches"],strict=True):
            m=min(w,stop-at)
            require(type(b) is list and len(b)==m,"batch extent")
            for j,row in enumerate(b):
                pos=at+j
                require(set(row)=={"position","visible","output","finite","ready"} and
                        type(row["position"]) is int and row["position"]==pos and
                        row["finite"] is True and row["ready"] is True,"row")
                digest(row["visible"])
                digest(row["output"])
                if runs==0:
                    serial[pos]=(row["visible"],row["output"])
                else:
                    inputs,output=serial[pos]
                    require(inputs==row["visible"],f"visible input drift at {pos}")
                    if output!=row["output"]:
                        if first is None:
                            first=dict(width=w,role=role,repeat=rep,position=pos)
                        changed+=1
                    total+=1
        runs+=1
    return dict(runs=runs,comparisons=total,differences=changed,first=first,deploy=False)


if __name__=="__main__":
    try:
        _,file,pin=sys.argv
        raw=Path(file).read_bytes()
        require(sha(raw)==pin,"pin")
        data=json.loads(raw,object_pairs_hook=unique)
        result=check(data["plan"],data["records"])
        print(canon(result))
        sys.exit(2 if result["differences"] else 0)
    except (KeyError,ValueError,TypeError,OSError,OverflowError) as exc:
        print("HOLD",exc,file=sys.stderr)
        sys.exit(1)
