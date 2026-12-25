# SPDX-License-Identifier: Apache-2.0
"""Detect unordered conflicting accesses in a small, pinned event DAG."""
import json
from pathlib import Path
import sys

from .integrity import canon, digest, require, sha, unique


def uint(x):
    return type(x) is int and 0<=x<2**64


def audit(trace):
    require(set(trace)=={"resources","events","contract","closed","completion"},
            "trace schema")
    digest(trace["contract"])
    require(trace["closed"] is True,"unclosed")
    pools=trace["resources"]
    events=trace["events"]
    require(type(pools) is dict and pools and
            all(k.strip() and uint(n) and n for k,n in pools.items()),"resource")
    require(type(events) is list and 1<=len(events)<=4096,"trace extent")
    ancestors=[]
    uses={p:[] for p in pools}
    first=None
    hazards=0
    reads=writes=0
    for i,event in enumerate(events):
        require(type(event) is dict and set(event)=={"id","after","accesses"}
                and uint(event["id"]) and event["id"]==i,"event order")
        deps=event["after"]
        require(type(deps) is list and all(uint(j) and j<i for j in deps)
                and len(set(deps))==len(deps),"invalid predecessor")
        bits=0
        for j in deps:
            bits|=ancestors[j] | (1<<j)
        ancestors.append(bits)
        accesses=event["accesses"]
        require(type(accesses) is list and len(accesses)<=32,"access count")
        for access in accesses:
            require(type(access) is list and len(access)==4,"access schema")
            pool,offset,count,op=access
            require(pool in pools and uint(offset) and uint(count) and count
                    and offset+count<=pools[pool] and op in ("R","W","RW"),"access")
            reads+=int("R" in op)
            writes+=int("W" in op)
            end=offset+count
            for j,base,limit,old in uses[pool]:
                if bits & (1<<j) or (old==op=="R"):
                    continue
                lo,hi=max(offset,base),min(end,limit)
                if lo>=hi:
                    continue
                require(j!=i,"overlapping accesses inside event; use RW or split engines")
                hazards+=1
                if first is None:
                    first=dict(earlier=j,later=i,resource=pool,offset=lo,length=hi-lo,
                               operations=[old,op])
            uses[pool].append((i,offset,end,op))
    require(all(uses.values()) and reads and writes,"empty coverage")
    require(uint(trace["completion"]) and trace["completion"]==len(events)-1 and
            not events[-1]["accesses"] and ancestors[-1]==(1<<(len(events)-1))-1,
            "completion does not cover all work")
    return dict(events=len(events),read_ranges=reads,write_ranges=writes,
                conflicts=hazards,first=first,deploy=False,scope="declared edges and physical ranges")


if __name__=="__main__":
    try:
        _,path,pin=sys.argv
        data=Path(path).read_bytes()
        require(sha(data)==pin,"trace pin")
        result=audit(json.loads(data,object_pairs_hook=unique))
        print(canon(result))
        sys.exit(2 if result["conflicts"] else 0)
    except (ValueError,KeyError,TypeError,OSError,OverflowError) as exc:
        print("HOLD",exc,file=sys.stderr)
        sys.exit(1)
