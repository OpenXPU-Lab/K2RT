"""Choose graph replicas for one logical K200 from admitted memory and checked measurements."""
from hashlib import sha256
import json
from pathlib import Path
import sys

if __package__:
    from .resident_queue import ReplicaQueue
else:
    from resident_queue import ReplicaQueue


def workload_key(plan_sha256, platform, model, precision, shape, weights, executor):
    record=dict(plan=plan_sha256,platform=platform,model=model,precision=precision,
                shape=shape,weights=weights,executor=executor)
    return sha256(json.dumps(record,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _portfolio():
    # The installed graph tools ship the same portfolio.py as the source tree.
    root=Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root))
    try:
        from compiler import portfolio
    finally:
        sys.path.pop(0)
    if Path(portfolio.__file__).resolve()!=root/"compiler/portfolio.py":
        raise ValueError("replica portfolio module origin")
    return portfolio


def _measured(capacities,minimum,requests,key,profile):
    rows=profile.get("arms")
    if type(rows) is not list or len(rows)!=4:
        raise ValueError("incomplete profile")
    for i,row in enumerate(rows):
        domains=[0] if i in (0,3) else [0,1]
        if type(row) is not dict:
            raise ValueError("invalid measured arm")
        done=row.get("completed")
        if (row.get("domains")!=domains or any(type(pd) is not int for pd in row["domains"])
                or type(done) is not list or len(done)!=len(domains)
                or not all(type(n) is int and n>0 for n in done) or sum(done)!=requests
                or type(row.get("wall_ns")) is not int or row["wall_ns"]<=0):
            raise ValueError("invalid measured arm")
    a,b,c,d=(r["wall_ns"] for r in rows)
    # A tie or conflicting orders only admit the incumbent. Otherwise the
    # upper median of the two whole-batch samples preserves strict dominance.
    choices=[((0,),(a,d))]
    if (a<b and d<c) or (a>b and d>c):
        choices.append(((0,1),(b,c)))
    p=_portfolio()
    contract="resident-replica-batch-v1"
    hardware="sdk:"+p.digest(key)
    limits=p.Limits(hardware,frozenset(),frozenset((contract,)),tuple(capacities))
    op=p.Op("replica-batch",(requests,),"opaque",p.digest([key,minimum,requests]))
    view=p.View("request-batch","host")
    registry=p.Registry()
    for domains,times in choices:
        peak=tuple(minimum if pd in domains else 0 for pd in range(2))
        proof=p.digest([profile,domains])
        offer=p.Offer("replicas-"+str(len(domains)),(op,),view,view,hardware,
                      frozenset(),contract,peak,times,proof)
        p.check(offer.fits(limits),"replica capacity drift")
        registry.register(offer,lambda domains=domains:domains)
    plan=registry.choose((op,),view,view,limits)
    selected,=plan.invoke()
    reason=("dual replicas reduced warm batch time in both orders" if len(selected)==2
            else "single domain retained")
    return selected,reason,plan.record()


def _placement(capacities,minimum,requests,key,profile,steady):
    if (len(capacities)!=2 or type(minimum) is not int or minimum<=0 or
        any(type(n) is not int or n<0 for n in capacities) or type(requests) is not int or requests<=0
        or type(steady) is not bool):
        raise ValueError("invalid logical-card capacity or request count")
    eligible=tuple(i for i,cap in enumerate(capacities) if cap>=minimum)
    if not eligible:raise MemoryError("graph replica cannot fit in either admitted domain")
    if len(eligible)==1:return eligible,"capacity",None
    if not steady or profile is None:return (eligible[0],),"single-domain default",None
    if (type(profile) is not dict or type(profile.get("version")) is not int or
            profile["version"]!=1 or profile.get("backend")!="sdk" or
            type(key) is not str or not key or profile.get("key")!=key or
            any(type(profile.get(k)) is not int or profile[k]<=0 for k in ("requests","minimum_bytes"))):
        raise ValueError("incompatible hardware, software, precision or graph profile")
    if requests!=profile["requests"] or minimum!=profile["minimum_bytes"]:
        return (eligible[0],),"no matching request-load measurement",None
    return _measured(capacities,minimum,requests,key,profile)


def placement(capacities,minimum,requests,key,profile=None,steady=False):
    return _placement(capacities,minimum,requests,key,profile,steady)[:2]


def load_profile(path,expected_sha256,*,plan=None):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=expected_sha256:raise ValueError("calibration file changed")
    def unique(pairs):
        obj=dict(pairs)
        if len(obj)!=len(pairs):raise ValueError("duplicate calibration field")
        return obj
    profile=json.loads(raw,object_pairs_hook=unique)
    if type(profile) is not dict or not profile:
        raise ValueError("expected a calibration profile")
    if plan is not None:
        evidence=profile.get("measured_files")
        peak=profile.get("peak_live_bytes")
        minimum=profile.get("minimum_bytes")
        if (type(evidence) is not dict or set(evidence)!={"plan.json","replicas.json"}
                or evidence["plan.json"]!=sha256(plan.read_bytes()).hexdigest()
                or not _portfolio().pin(evidence["replicas.json"]) or type(peak) is not int
                or type(minimum) is not int or not 0<peak<=minimum):
            raise ValueError("incomplete replica measurement or physical budget")
    return profile


def open_queue(create, capacities, minimum, requests, key, profile=None, steady=False):
    domains,reason,record=_placement(capacities,minimum,requests,key,profile,steady)
    decision=dict(domains=domains,reason=reason)
    if record is not None:
        decision["portfolio"]=record
    return ReplicaQueue(domains,create),decision
