"""Capacity and evidence gates for graph placement. No device calls."""
import hashlib
import json
from math import prod
from pathlib import Path
from statistics import median

MODES = ("pd0","rows","rows","pd0")
REQUESTS = 4


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def compiler_sources():
    """Bind live profiles to the installed export and decision path."""
    here = Path(__file__).resolve().parent
    paths = {name:here/name for name in ("lower.py","routes.py","run_routes.py","resident.py",
                                          "run_graph.py","portfolio_routes.py")}
    paths["compiler/portfolio.py"] = here.parent/"portfolio.py"
    paths["frameworks/torch/qwen_fixture.py"] = here.parents[1]/"frameworks/torch/qwen_fixture.py"
    return {name:digest(path.read_bytes()) for name,path in paths.items()}


def budget(ir, plan, arena):
    require(type(arena) is int and 0 < arena <= 2**32 and arena%256==0, "per-domain budget")
    base = len(ir["args"])-1
    m, k = ir["dims"][base]
    n = ir["dims"][ir["result"]][1]
    sizes = plan["shapes"]
    weights = [4*prod(t) for t in sizes[:base]]
    require(all(t[0]==m for t in sizes[base:]), "preserve row dimension")
    def aligned(v):
        return (v+255)//256*256

    def option(rows):
        memory, loads, reads, inputs = [], [], [], []
        for part in rows:
            memory.append((sum(map(aligned,weights))+sum(aligned(part*t[1]*4) for t in sizes[base:])) if part else 0)
            loads.append(sum(weights) if part else 0)
            reads.append(part*n*4)
            inputs.append(part*k*4)
        return dict(rows=rows, fits=max(memory)<=arena and rows[0]>0, granted_bytes=memory,
                    weight_h2d_once=loads, input_h2d_each=inputs, output_d2h_each=reads)
    return dict(pd0=option([m,0]), rows=option([m//2,m-m//2]))


def audit(arm, key, route):
    require(arm["route"]==route and arm["closed"] is True, "route or close")
    model = key["budget"][route]
    require(model["fits"], "capacity")
    chunks = arm["requests"]
    require(len(chunks)==REQUESTS, "request count")
    active = 1 if route=="pd0" else 2
    opened = arm["loaded"]
    require(len(opened["pd"])==2 and len({p["pid"] for p in opened["pd"][:active]})==active, "owner count")
    def stat(s, prompts, done, released=False):
        require(s["failed"]==0 and s["handles"]==s["storages"]==(0 if released else key["handles"])
                and s["graphs"]==done and s["nodes"]==done*key["nodes"] and len(s["pd"])==2, "graph count")
        for p, d in enumerate(s["pd"]):
            busy = p<active
            require(d["pd"]==p and d["status"]==d["sdk"]==0, "worker status")
            for field in ("pid","generation","stream"):
                require(d[field]==opened["pd"][p][field] and bool(d[field])==busy, "owner identity")
            require(d["capacity"]==busy*key["arena"] and d["peak_bytes"]==model["granted_bytes"][p]
                    and d["granted"]==busy*key["handles"], "memory")
            require(d["h2d_bytes"]==model["weight_h2d_once"][p]+prompts*model["input_h2d_each"][p] and
                    d["d2h_bytes"]==done*model["output_d2h_each"][p] and d["waits"]==busy*done and
                    d["launches"]==busy*done*key["nodes"], "transfer or wait")
            if released:
                require(d["free_bytes"]==d["largest_free"]==d["capacity"], "release")
    stat(opened,0,0)
    times = []
    last = arm["begin"]
    require(type(last) is int and last>0, "clock")
    for i,c in enumerate(chunks):
        require(all(type(c[k]) is int for k in ("begin","end","graph_begin","graph_end")) and
                last<c["begin"]<c["graph_begin"]<c["graph_end"]<c["end"], "request boundaries")
        stat(c["after"],i+1,i+1)
        require(c["reference"]==key["reference"][i] and c["elements"]==prod(key["shape"])
                and 0<=c["max_normalized_error"]<=1 and len(c["output"])==64, "numerics")
        times.append(c["end"]-c["begin"])
        last = c["end"]
    stat(arm["released"],REQUESTS,REQUESTS,True)
    require(type(arm["end"]) is int and last<arm["end"], "end time")
    return dict(cold=chunks[0]["end"]-arm["begin"], warm=median(times[1:]), batch=arm["end"]-arm["begin"])


def assess(key, profile=None, objective="batch"):
    """Replay both orders. Mock comparisons can never direct an SDK request."""
    require(objective in ("cold","warm","batch"), "objective")
    viable = [r for r in ("pd0","rows") if key["budget"][r]["fits"]]
    require(viable, "no feasible route")
    decision = dict(route=viable[0], reason="capacity" if len(viable)==1 else "no profile",
                    objective=objective, scores_ns=[])
    if profile is None:
        return decision
    require(profile["key"]==key, "stale platform, shape or program")
    arms = profile["arms"]
    require(len(arms)==4 and profile["version"]==1, "missing AB/BA")
    require(all(a["end"]<b["begin"] for a,b in zip(arms,arms[1:])), "overlapping runs")
    for i,(arm,r) in enumerate(zip(arms,MODES)):
        require(arm["pair"]==i//2 and arm["index"]==i, "pair or run")
        decision["scores_ns"].append(audit(arm,key,r))
    outputs = [[c["output"] for c in a["requests"]] for a in arms]
    require(outputs[0]==outputs[3] and outputs[1]==outputs[2], "non-repeatable results")
    if key["backend"]!="sdk":
        decision.update(reason="mock, no hardware timing")
    return decision


def _selection(key, profile, objective, *, archive=None, sha=None):
    if profile is None or key["backend"]!="sdk":
        return assess(key,profile,objective), None
    if __package__:
        from .portfolio_routes import _select_profile
    else:
        from portfolio_routes import _select_profile
    return _select_profile(key,profile,objective,archive=archive,sha=sha)


def choose(key, profile=None, objective="batch", *, archive=None):
    """Preserve the original return fields and share measured SDK selection."""
    return _selection(key,profile,objective,archive=archive)[0]


def replay(key,path,sha,objective,*,include_portfolio=False):
    raw = path.read_bytes()
    require(digest(raw)==sha, "profile digest")
    profile = json.loads(raw)
    require(type(profile) is dict, "missing route measurements")
    decision,evidence = _selection(key,profile,objective,sha=sha if include_portfolio else None)
    return dict(decision,portfolio=evidence) if include_portfolio else decision
