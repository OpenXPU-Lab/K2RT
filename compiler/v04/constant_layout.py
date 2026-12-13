"""Replan immutable, exclusive Q8_0 arenas after placement and fusion."""
from dataclasses import replace
from .commands import Launch, View, Copy, check_launch, check_view, overlaps


def expand_constants(steps, caps, weights, packing, compact, expanded):
    """Use 66 bytes per 32 coefficients. Never truncate a physical pointer."""
    if not expanded.bfcode or compact.bfcode:
        raise ValueError("expected compact to BF-code conversion")
    return resize_constants(steps, caps, weights, packing, compact, expanded, 66)


def resize_constants(steps, caps, weights, packing, compact, expanded, block_bytes):
    """Place one immutable representation for all uses of each compact constant."""
    if block_bytes not in (18, 66):
        raise ValueError("unsupported K32 stride")
    packed = {p.destination:p for p in packing}
    raw = {w.view for w in weights}
    if (not packed or not packed.keys() <= raw or len(raw)!=len(weights) or
            len(packed)!=len(packing) or any(p.source!=p.destination for p in packing)):
        raise ValueError("need dedicated, single-use immutable weight storage")
    capacities = dict(caps)
    remap = {}
    arenas = {(v.owner,v.allocation) for v in raw}
    for key in arenas:
        pos = 0
        spans = sorted((v for v in raw if (v.owner,v.allocation)==key),key=lambda v:v.offset)
        if any(overlaps(x,y) for x,y in zip(spans,spans[1:])):
            raise ValueError("aliases in immutable arena")
        for v in spans:
            check_view(v,caps,alignment=64)
            size = v.size
            if v in packed:
                if size!=packed[v].shape.bytes or size%34:
                    raise ValueError("bad compact weight size")
                size = size//34*block_bytes
            pos = (pos+63)&-64
            remap[v] = replace(v,offset=pos,size=size)
            pos += size
        if pos > (1<<32)-64:
            raise ValueError("expanded constants exceed KL1 aperture; partition first")
        capacities[key] = pos

    def resident(v):
        return isinstance(v,View) and (v.owner,v.allocation) in arenas

    def resolve(view):
        # Fused adjacent constants remain adjacent; reject partial aliases/gaps.
        spans = sorted((v for v in packed if overlaps(v,view)),key=lambda v:v.offset)
        if not spans or spans[0].offset!=view.offset or sum(v.size for v in spans)!=view.size:
            raise ValueError("incomplete fused weight coverage")
        for a,b in zip(spans,spans[1:]):
            if a.offset+a.size!=b.offset or remap[a].offset+remap[a].size!=remap[b].offset:
                raise ValueError("non-contiguous fused weights")
        return replace(remap[spans[0]],size=sum(remap[v].size for v in spans))

    def transform(cmd):
        if isinstance(cmd,Copy) and (resident(cmd.source) or resident(cmd.destination)):
            raise ValueError("immutable arena cannot be scratch")
        if not isinstance(cmd,Launch):
            return cmd
        if cmd.kernel in compact.KERNELS:
            w,x,y,*args = cmd.arguments
            if resident(x) or resident(y):
                raise ValueError("activation aliases a constant")
            kernel = expanded.KERNELS[compact.KERNELS.index(cmd.kernel)]
            cmd = replace(cmd,kernel=kernel,arguments=(resolve(w),x,y,*args))
        else:
            if any(resident(v) and (v not in remap or v in packed) for v in cmd.arguments):
                raise ValueError("unexpected constant alias")
            cmd = replace(cmd,arguments=tuple(remap[v] if resident(v) else v for v in cmd.arguments))
        check_launch(cmd,cmd.kernel,capacities)
        return cmd
    if any(resident(v) for step in steps for v in step.io.values()):
        raise ValueError("immutable arena contains graph IO")
    new_steps = tuple(replace(step,commands=tuple(map(transform,step.commands))) for step in steps)
    return (new_steps,capacities,tuple(replace(w,view=remap[w.view]) for w in weights),
            tuple(replace(p,source=remap[p.source],destination=remap[p.destination]) for p in packing))

def retile(steps, caps, packing, wide, narrow):
    """Switch underfilled projections to narrower output tiles across all uses.

    The K dimension, output order and byte count do not change. When two
    adjacent panels fuse, treat the entire fused span as one layout decision.
    """
    from .q8_panel import Packing
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Placed(Packing):
        narrow: bool

    if wide.group != 32 or narrow.group != 16 or wide.bfcode or narrow.bfcode:
        raise ValueError("retile needs two compact profiles")
    arenas = {}
    for panel in packing:
        v = panel.destination
        if panel.source != v or panel.shape.bytes != v.size:
            raise ValueError("retile requires exclusive compact storage")
        check_view(v, caps, alignment=64)
        arenas.setdefault((v.owner, v.allocation), []).append(v)
    for views in arenas.values():
        views.sort(key=lambda v:v.offset)
        if any(overlaps(a,b) for a,b in zip(views,views[1:])):
            raise ValueError("overlapping packed constants")

    def reject_aliases(values):
        for v in values:
            if isinstance(v,View) and any(overlaps(v,y) for y in arenas.get((v.owner,v.allocation),())):
                raise ValueError("unexpected packed constant alias")

    decisions = {}
    revised = []
    for step in steps:
        commands = []
        reject_aliases(step.io.values())
        for cmd in step.commands:
            if isinstance(cmd,Copy):
                reject_aliases((cmd.source,cmd.destination))
            if isinstance(cmd,Launch):
                reject_aliases(cmd.arguments[1:] if cmd.kernel in wide.KERNELS else cmd.arguments)
            if isinstance(cmd,Launch) and cmd.kernel in wide.KERNELS:
                w,_,_,n,k,_,_ = cmd.arguments
                use_small = n <= 16*cmd.kernel.cluster_count*cmd.kernel.core_count
                matched = sorted((p for p in packing if overlaps(p.destination,w)),key=lambda p:p.destination.offset)
                pos = w.offset
                for panel in matched:
                    v = panel.destination
                    if v.offset!=pos or panel.shape.inputs!=k or decisions.setdefault(v,use_small)!=use_small:
                        raise ValueError("mixed or partial tile layout")
                    pos += v.size
                if pos!=w.offset+w.size:
                    raise ValueError("weight span missing")
                if use_small:
                    cmd = replace(cmd,kernel=narrow.KERNELS[wide.KERNELS.index(cmd.kernel)])
                    check_launch(cmd,cmd.kernel,caps)
            commands.append(cmd)
        revised.append(replace(step,commands=tuple(commands)))
    if len(decisions)!=len(packing):
        raise ValueError("unused packed constant")
    return tuple(revised),tuple(Placed(p.source,p.destination,p.shape,decisions[p.destination]) for p in packing)
