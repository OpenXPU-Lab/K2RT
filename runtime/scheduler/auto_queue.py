"""Choose graph replicas for one logical K200 from admitted memory and checked measurements."""
from hashlib import sha256
import json

if __package__:
    from .resident_queue import ReplicaQueue
else:
    from resident_queue import ReplicaQueue


def workload_key(plan_sha256, platform, model, precision, shape, weights, executor):
    record=dict(plan=plan_sha256,platform=platform,model=model,precision=precision,
                shape=shape,weights=weights,executor=executor)
    return sha256(json.dumps(record,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def placement(capacities,minimum,requests,key,profile=None,steady=False):
    if (len(capacities)!=2 or type(minimum) is not int or minimum<=0 or
        any(type(n) is not int or n<0 for n in capacities) or type(requests) is not int or requests<=0):
        raise ValueError("invalid logical-card capacity or request count")
    eligible=tuple(i for i,cap in enumerate(capacities) if cap>=minimum)
    if not eligible:raise MemoryError("graph replica cannot fit in either admitted domain")
    if len(eligible)==1:return eligible,"capacity"
    if not steady or not profile:return (eligible[0],),"single-domain default"
    if profile["version"]!=1 or profile["backend"]!="sdk" or profile["key"]!=key:
        raise ValueError("incompatible hardware, software, precision or graph profile")
    if requests!=profile["requests"] or minimum!=profile["minimum_bytes"]:
        return (eligible[0],),"no matching request-load measurement"
    rows=profile["arms"]
    if len(rows)!=4:raise ValueError("incomplete profile")
    for i,row in enumerate(rows):
        domains=[0] if i in (0,3) else [0,1]
        if row["domains"]!=domains or sum(row["completed"])!=requests or len(row["completed"])!=len(domains) or \
           not all(type(n) is int and n>0 for n in row["completed"]) or type(row["wall_ns"]) is not int or row["wall_ns"]<=0:
            raise ValueError("invalid measured arm")
    a,b,c,d=(r["wall_ns"] for r in rows)
    if b<a and c<d:return (0,1),"dual replicas reduced warm batch time in both orders"
    return (0,),"single domain retained"


def load_profile(path,expected_sha256):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=expected_sha256:raise ValueError("calibration file changed")
    return json.loads(raw)


def open_queue(create, capacities, minimum, requests, key, profile=None, steady=False):
    domains,reason=placement(capacities,minimum,requests,key,profile,steady)
    return ReplicaQueue(domains,create),dict(domains=domains,reason=reason)
