# SPDX-License-Identifier: Apache-2.0
"""Build typed graph segments only. Loading, admission and execution stay with K2RT."""
from dataclasses import dataclass
from hashlib import sha256
import json
from compiler.v04.commands import BUFFER, U32, View, Launch, Wait, Kernel, Signature, check_launch

BASE = '5799da5fd259905dacac6dd822092b0710e8d3fd88ebdd5a5481fdae39cb9ddd'
CONTRACT = 'q40.W13.dual-A8.split.scaleZeroPositive.act37.silu31.fp32'
H, I, GUARD = 3584, 18944, 256
SLICED = frozenset(('g', 'u', 'gp', 'up', 'dp', 'gw', 'gs', 'uw', 'us', 'dw', 'ds'))
def require(ok, why):
    if not ok:
        raise ValueError(why)


@dataclass
class Local:
    pd: int
    rank: int
    segments: tuple
    objects: dict
    data: dict
    writes: dict
    images: dict


def part(v, rank):
    n = v.size // 2
    require(n * 2 == v.size and n % GUARD == 0 and type(rank) is int and rank in (0, 1), "extent")
    return View(v.owner, v.allocation, v.offset + rank*n, n)


def plan(frozen, *, pd, rank, contract, images, serial=False):
    """rank=None reproduces both full baseline arms. An integer selects the logical half."""
    require(type(frozen) is bytes and sha256(frozen).hexdigest() == BASE, "design")
    require(type(pd) is int and pd in (0, 1), "pd")
    require(rank is None or (type(rank) is int and rank in (0, 1)), "rank")
    require(type(serial) is bool and (rank is None or not serial), "mode")
    d = json.loads(frozen)
    require(d["contract"] == contract == CONTRACT, "precision")
    require(images == {k:m["loader_sha256"] for k,m in d["images"].items()}, "images")
    split = rank is not None
    sizes = {k:n // (2 if split and k in SLICED else 1) for k,n in d["spans"].items()}
    order = "x gw gs gp uw us up dw ds dp hq hparams hr h0 h1 iq iparams ir i0 i1 g u z y".split()
    require(set(order)==sizes.keys(), "inventory")
    objects = {k:View(pd,i,0,sizes[k]+2*GUARD) for i,k in enumerate(order,1)}
    data = {k:View(pd,v.allocation,GUARD,sizes[k]) for k,v in objects.items()}
    writes = dict(data)
    if split:
        # Both local writes land directly in their canonical full-vector halves.
        for k in ("z","y"):
            writes[k] = part(data[k],rank)
    caps = {(pd,v.allocation):v.size for v in objects.values()}
    segments = []
    pending = []
    for event in d["events"]:
        for key in event["commands"]:
            row = d["calls"][key]
            tag = row["role"]
            meta = d["images"][tag]
            args = list(row["args"])
            if split and tag in ("n64","n64d","sum"):
                k,n = args[3:5]
                require((k,n) in ((I,H),(H,I)) and args[5:8] == [1,0,n] and n%512 == 0, "shape")
                args[4] = args[7] = n//2
            if split and tag == "silu":
                args[4] = I//2
            kinds = tuple(U32 if type(v) is int else BUFFER for v in args)
            vals = tuple(v if type(v) is int else
                         (writes[v] if v in event["writes"] else data[v]) for v in args)
            def extent(s, expected=tuple(x for x in vals if type(x) is int),
                       lengths=tuple(x.size for x in vals if isinstance(x,View))):
                require(s == expected, "scalars")
                return lengths
            kernel = Kernel(Signature("mlp32",(),(key,)),meta["symbol"],kinds,meta["clusters"],
                            meta["cores"],frozenset({"kl1."+meta["engine"]}),extent,pointer_alignment=GUARD)
            op = Launch(pd,kernel,vals)
            check_launch(op,kernel,caps)
            pending.append(op)
        if serial or (split and event["graph"]=="silu") or event["graph"]=="sum_d":
            segments.append(tuple(pending)+(Wait(pd),))
            pending = []
    require(not pending and sum(len(s)-1 for s in segments)==13, "order")
    return Local(pd,rank,tuple(segments),objects,data,writes,dict(images))


def transfers(a,b):
    """Home a owns X at entry and receives complete Y. Each edge needs D2H then H2D."""
    require(a.pd != b.pd and {a.rank,b.rank} == {0,1}, "routes")
    def edge(src,dst):
        require(src.size == dst.size and src.owner != dst.owner, "edge")
        return src,dst
    return ((edge(a.data["x"],b.data["x"]),),
            (edge(a.writes["z"],part(b.data["z"],a.rank)),
             edge(b.writes["z"],part(a.data["z"],b.rank))),
            (edge(b.writes["y"],part(a.data["y"],b.rank)),))
