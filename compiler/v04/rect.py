"""Asymmetric residual expansion for shared, sharded and tiled constants.

This is a separate precision contract from the symmetric expansion. Folded
and wide products keep their activation layout but consume two weight planes.
The general schedule is constructed first. Relocation knows about constant
ranges only; an unfamiliar touch or a missing consumer fails closed.
"""
from dataclasses import replace
from hashlib import sha256
from collections import defaultdict
from .commands import View, Launch, Copy, check_launch, check_view, overlaps
from .matrix import kernel, require
from . import stacked, wide

BIN="72545c5adee24d6620ad7ed9cad7f5c738ae5dc645cf4b7568ade966267db64a"
ELF="75708ef9b7388b721416a05a3a342e07f04d6fc8d56a3befcede00502dd6eeb8"

def image(directory):
    data=(directory/"rect.bin").read_bytes()
    require(len(data)==3612 and sha256(data).hexdigest()==BIN and
            sha256((directory/"rect.elf").read_bytes()).hexdigest()==ELF,"rect image")
    return {REDUCE.symbol:(dict(sha256=BIN,elf_sha256=ELF,payload_bytes=len(data),pc=0),data)}

def spans(a):
    n,rows,f=a
    require(0<n and n%32==0 and 1<=rows<=32 and (f==1 or (rows==1 and f==3)) and
            2*n*f<=131072,"rect geometry")
    return (4*2*n*f*(3*f if rows==1 else 96),192,128,4*n*rows)

REDUCE=kernel("k2rt_rect_sum",4,3,spans)

def compact(steps, capacities, weights, packing, layouts, mode):
    """Take a historical preset or a qualified predicate receiving full (N, K)."""
    custom = callable(mode)
    require(custom or mode in ("all","wide","deep","body","extreme"),"unknown rectangular policy")
    caps=dict(capacities)
    panels={p.source:p for p in packing}
    require(len(panels)==len(packing) and all(p.source==p.destination for p in packing),"aliased packing")
    def key(v):return (v.owner,v.allocation)
    by_arena=defaultdict(list)
    for w in weights:
        by_arena[key(w.view)].append(w.view)
    by_view={w.view:w for w in weights}
    def select(p):
        # A divided matrix is encoded only once. Use its original geometry
        # for both halves even when the physical partitions differ in width.
        shape=getattr(by_view.get(p.source),"full_shape",p.shape)
        n,k=shape.outputs,shape.inputs
        if custom:
            selected = mode(n, k)
            require(type(selected) is bool, "rectangular shape policy must return a bool")
            return selected
        if mode=="extreme":return n>=8*k
        return mode=="all" or (mode=="wide" and n>k) or (mode=="deep" and k>n) or (mode=="body" and n<=k)
    chosen={v for v,p in panels.items() if select(p)}
    require(chosen,"no compatible compact weights")
    new={}
    scale_base={}
    for lane,views in by_arena.items():
        end=offset=0
        for v in sorted(views,key=lambda a:a.offset):
            check_view(v,capacities,alignment=64)
            require(v.offset>=end,"overlapping constants")
            end=v.offset+v.size
            size=v.size
            if v in panels:
                shape=panels[v].shape
                require(size==3*(shape.outputs*shape.inputs+64),"invalid input precision")
                scale_base[replace(v,offset=end-192,size=192)]=v
                if v in chosen:size=size//3*2
            offset=(offset+63)&-64
            new[v]=replace(v,offset=offset,size=size)
            offset+=size
        caps[lane]=(offset+63)&-64
    require(panels.keys()<=new.keys(),"unknown weight")
    def ordinary(v):
        if not isinstance(v,View) or key(v) not in by_arena:return v
        require(v in new and v not in panels,"unexpected constant access")
        return new[v]
    def lower(step):
        for v in step.io.values():require(key(v) not in by_arena,"mutable constant")
        output=[]
        # Only paired products and their reducers may touch raw FC storage.
        # Different groups may overwrite a private scratch span many times.
        buffers=defaultdict(set)
        for op in step.commands:
            if isinstance(op,Launch) and op.kernel in (stacked.PRODUCT,wide.PRODUCT):
                buf=op.arguments[3]
                buffers[key(buf)].add(buf)
        def outside(v):
            if isinstance(v,View):
                require(not any(overlaps(v,t) for t in buffers.get(key(v),())),"observable product workspace")
        for v in step.io.values():outside(v)
        commands=iter(step.commands)
        for cmd in commands:
            if isinstance(cmd,Copy):
                outside(cmd.source)
                outside(cmd.destination)
                require(all(key(v) not in by_arena for v in (cmd.source,cmd.destination)),"copy of constant")
            if not isinstance(cmd,Launch):
                output.append(cmd)
                continue
            if cmd.kernel not in (stacked.PRODUCT,wide.PRODUCT):
                for arg in cmd.arguments:outside(arg)
                output.append(replace(cmd,arguments=tuple(map(ordinary,cmd.arguments))))
                continue
            last=next(commands,None)
            single=cmd.kernel==stacked.PRODUCT
            require(isinstance(last,Launch) and cmd.owner==last.owner and
                    last.kernel==(stacked.REDUCE if single else wide.REDUCE),"unpaired product")
            a,u,w,out,p,f,mp,width,k,t=cmd.arguments
            products,meta,scales,y,n,m_or_f,terms=last.arguments
            rows=1 if single else m_or_f
            require(p==3 and terms==9 and width==3*n*f and (f==m_or_f if single else f==1 and rows>1)
                    and scales in scale_base and mp==32 and
                    products==replace(out,offset=out.offset+64*t,size=out.size-64*t),"product metadata")
            v=scale_base[scales]
            for arg in (a,u,w,meta,scales,y):outside(arg)
            require(panels[v].shape.inputs==f*k and
                    panels[v].shape.outputs==(layouts[v].outputs if v in layouts else n),"matrix dimensions")
            nv=new[v]
            delta=w.offset-v.offset
            per=n*f*k
            require(key(v)==key(w) and w.size==3*per and 0<=delta and delta%w.size==0 and
                    delta+w.size<=v.size-192 and v.size==3*(per+64 if v not in layouts else
                        layouts[v].outputs*f*k+64) and (v not in layouts or n==layouts[v].channels_per_chunk),
                    "invalid weight tile")
            planes=2 if v in chosen else 3
            tw=replace(nv,offset=nv.offset+delta//3*planes,size=per*planes)
            ts=replace(nv,offset=nv.offset+nv.size-64*planes,size=64*planes)
            pitch=planes*n*f
            buf=replace(out,size=t*(64+4*mp*pitch))
            output.append(replace(cmd,arguments=(a,u,tw,buf,planes,f,mp,pitch,k,t)))
            args=(replace(products,size=buf.size-64*t),meta,ts,y,n)
            output.append(Launch(cmd.owner,REDUCE,(*args,rows,f)) if planes==2 else
                          replace(last,arguments=(*args,m_or_f,terms)))
        # A static graph may reference a subset of weights in a particular call.
        for cmd in output:
            if isinstance(cmd,Launch):check_launch(cmd,cmd.kernel,caps)
        return replace(step,commands=tuple(output))
    graph=tuple(map(lower,steps))
    updated={new[v]:replace(layout,data=replace(new[v],size=new[v].size-(128 if v in chosen else 192)))
             for v,layout in layouts.items()}
    return (graph,caps,tuple(replace(w,view=new[w.view]) for w in weights),
            tuple(replace(p,source=new[p.source],destination=new[p.source]) for p in packing),updated)
