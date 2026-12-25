"""Lifetime analysis and explicit software-managed workspace selection for ordered streams."""
from dataclasses import dataclass, replace
from .commands import View, Launch, Wait, Operation, check_launch, check_view


@dataclass(frozen=True)
class Interval:
    owner: int
    slot: int
    size: int
    begin: int
    end: int
    touches: int


def analyze(commands, extents, *, transient=()):
    """Only single ordered streams. Scratch slots must be fully defined before reading.

    Caller-owned inputs and visible outputs stay live through upload and inspection.
    transient names must refer to internal allocator-owned SSA tensors without aliases.
    """
    spans={}
    commands=tuple(commands)
    for t,cmd in enumerate(commands):
        if isinstance(cmd,Wait): continue
        if not isinstance(cmd,Launch): raise ValueError("explicit transfer or unsupported stream")
        check_launch(Operation(cmd.owner,cmd.kernel.signature,cmd.arguments),cmd.kernel,extents)
        for a in cmd.arguments:
            if not isinstance(a,View): continue
            k=(a.owner,a.allocation)
            first,_,traffic=spans.get(k,(t,t,0))
            spans[k]=(first,t,traffic+a.size)
    if not set(transient)<=spans.keys(): raise ValueError("unknown scratch tensor")
    return [Interval(pd,slot,extents[pd,slot],lo if (pd,slot) in transient else 0,
                     hi if (pd,slot) in transient else len(commands),traffic)
            for (pd,slot),(lo,hi,traffic) in spans.items()]


def schedule(intervals,budget):
    """Budget is per domain in bytes. No cross-domain reuse or oversubscription."""
    if any(type(v) is not int or v<0 for v in budget.values()): raise ValueError("budget")
    live={}
    bins={}
    seen=set()
    for x in intervals:
        key=x.owner,x.slot
        if key in seen or x.owner not in budget or min(x.begin,x.slot)<0 or x.size<=0 or x.touches<=0 or x.end<x.begin:
            raise ValueError("invalid tensor interval")
        seen.add(key)
    # Priority is the number of bytes served per byte reserved, then useful traffic.
    for x in sorted(intervals,key=lambda v:(-v.touches/v.size,-v.touches,v.slot)):
        need=(x.size+63)&~63
        used=bins.setdefault(x.owner,[])
        ranges=sorted((start,end) for prev,start,end in used if x.begin<=prev.end and prev.begin<=x.end)
        off=0
        for start,end in ranges:
            if off+need<=start:break
            off=max(end,off)
        if off+need<=budget[x.owner]:
            used.append((x,off,off+need))
            live[x.owner,x.slot]=off
    return live,{pd:max((v[2] for v in used),default=0) for pd,used in bins.items()}


def relocate(commands,extents,budget,*,transient=()):
    """Return the same graph and a view translator, with a single fast arena per PD."""
    intervals=analyze(commands,extents,transient=transient)
    offsets,lengths=schedule(intervals,budget)
    arenas={pd:max((slot for owner,slot in extents if owner==pd),default=-1)+1 for pd in lengths}
    sizes={k:value for k,value in extents.items() if k not in offsets}
    sizes.update({(pd,arenas[pd]):size for pd,size in lengths.items() if size})
    def translate(a):
        if not isinstance(a,View): return a
        check_view(a,extents)
        key=a.owner,a.allocation
        if key not in offsets:return a
        return View(a.owner,arenas[a.owner],offsets[key]+a.offset,a.size)
    placed=[]
    for cmd in commands:
        if isinstance(cmd,Launch):
            cmd=replace(cmd,arguments=tuple(map(translate,cmd.arguments)))
            check_launch(Operation(cmd.owner,cmd.kernel.signature,cmd.arguments),cmd.kernel,sizes)
        placed.append(cmd)
    return tuple(placed),translate,sizes,{pd:(arenas[pd],n) for pd,n in lengths.items() if n}
