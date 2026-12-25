# SPDX-License-Identifier: Apache-2.0
"""Translate an existing resident export plan to its local KL1 calls."""
from math import prod
import json

from .kl1_operators import _entries, _nominate
from .platform import lower, routes
from .portfolio import Limits, Op, View, check, digest, pin, vector


def _program(raw, key):
    # run_routes stores the exact plan.json hash before selecting placement.
    check(type(raw) is bytes and routes.digest(raw)==key["program"], "export plan identity")
    document = json.loads(raw)
    ir = document["ir"]
    nodes = ir["nodes"]
    base = len(ir["args"])
    dims = [tuple(t) for t in ir["dims"]]
    check(0<base and 1<=len(nodes)<=64 and len(dims)==base+len(nodes)
          and all(len(t) in (1,2) and vector(t,1) and prod(t)<2**31 for t in dims)
          and ir["result"]==len(dims)-1 and list(dims[-1])==key["shape"], "export dimensions")
    params = set(range(base-1))
    reads = set()
    for y,node in enumerate(nodes,base):
        a,b = node["x"],node["w"]
        check(type(node["y"]) is int and node["y"]==y and
              dims[y]==lower.result_shape(node["op"],a,b,dims[:y],params),
              "resident SSA result")
        reads.add(a)
        if b is not None:
            reads.add(b)
    check(reads==set(range(len(dims)-1)), "dead value in resident export")
    plan = lower.allocate(ir)
    check(digest(plan)==digest(document["allocation"]) and
          len(nodes)==key["nodes"] and len(plan["shapes"])==key["handles"],
          "resident allocation drift")
    check(digest(routes.budget(ir,plan,key["arena"]))==digest(key["budget"]),
          "placement budget drift")
    return nodes,dims,plan["slots"]


def nominate_export(key, program, *, profile=None, sha256=None, objective="batch"):
    """Reuse routes.choose/replay and the exact Tensor ABI for each physical shard.

    The owner supplies the original run_routes key and program bytes. Only a
    full-graph calibration may affect placement. Never divide that time among
    the individual calls or grant device access here.
    """
    check(key["backend"] in ("sdk","mock") and (profile is None)==(sha256 is None),
          "backend or incomplete profile")
    check("platform" in key, "live platform required")
    platform = key["platform"]
    check(platform["compiler"]==routes.compiler_sources() and
          all(pin(platform["files"].get(name)) for name in
              ("libk2rt_tensor.so","libk2rt.so","k2rt-tensor-worker")), "graph source or file identity")
    nodes,dims,slots = _program(program,key)
    decision = (routes.choose(key,objective=objective) if profile is None else
                routes.replay(key,profile,sha256,objective))
    return _shards(key,nodes,dims,slots,decision,digest(platform))


def _shards(key,nodes,dims,slots,decision,hardware):
    route = decision["route"]
    shards = key["budget"][route]["rows"]
    graph = digest([hardware,key,route])
    entries = _entries()
    calls = []
    for pd,rows in enumerate(shards):
        if not rows:
            continue
        domain = f"pd{pd}"
        view = View("f32",domain)
        for index,node in enumerate(nodes):
            kind = node["op"]
            x,w,y = node["x"],node["w"],node["y"]
            shape = (rows,dims[x][1])
            if kind=="linear":
                shape += (dims[y][1],)
            bindings = (slots[x],None if w is None else slots[w],slots[y])
            op = Op(kind,shape,"f32",digest([graph,index,pd,bindings]))
            limits = Limits(hardware,frozenset((domain,)),
                            frozenset(("xdnn-f32-"+kind,)),(key["arena"],)*2)
            ticket = _nominate(entries,op,limits,profile="tensor-"+route,source=view,target=view)
            calls.append(dict(ticket,pd=pd,index=index,slots=bindings))
    return dict(graph=graph,decision=decision,calls=tuple(calls),deploy=False)
