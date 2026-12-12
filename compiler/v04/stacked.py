"""Contract three signed planes into a single physical FC for short M.

Reinterpret X as [3*F,K/F] in a zero-padded 32-row panel, W as
[3*N*F,K/F]. The library uses unit scales. The consumer selects only
matching K partitions and applies each plane scale before reduction.
Floating-point rounding, order and optionally term count change: opt in only.
"""
from dataclasses import replace
from hashlib import sha256
from .commands import U32, View, Launch, check_launch, Copy
from .matrix import TRIPLE, SIX, FC, kernel, require

def product_spans(a):
    planes,f,m,n,k,t=a
    require(planes in (2,3) and f in (1,3) and m==32 and t==1 and 0<n<=131072 and n%(32*planes*f)==0
            and 0<k*f<=16384 and k%64==0 and n*k<=0x7fffffff,"invalid stacked FC")
    return (m*k,128,n*k,64+4*m*n)

def sum_spans(a):
    n,f,t=a
    require(n>0 and n%32==0 and f in (1,3) and 3*n*f<=131072 and t in (6,9),"invalid stacked sum")
    return 4*(2*f+f)*3*n*f,192,192,4*n

PRODUCT=replace(FC,kinds=FC.kinds+(U32,U32),pointer_spans=product_spans)
REDUCE=kernel("k2rt_stacked_sum",4,3,sum_spans)
BIN="22e6a0c0ec8b37b79d3793d58f1ea9e9b73f6ffc9455353aa6c83bb54d7de58e"
ELF="c85e3fe8ca57720ff363198638db055b9cf42ca7b067c661d142aa48a4bc63c1"
def image(directory):
    data=(directory/"stacked.bin").read_bytes()
    require(len(data)==2952 and sha256(data).hexdigest()==BIN and
            sha256((directory/"stacked.elf").read_bytes()).hexdigest()==ELF,"stacked image")
    return {REDUCE.symbol:(dict(sha256=BIN,elf_sha256=ELF,payload_bytes=len(data),pc=0),data)}

def initialize(native,calls):
    import struct
    from .wide import PRODUCT as WIDE
    panels=set()
    scales=set()
    for call in calls:
        for op in call:
            if isinstance(op,Launch) and op.kernel==WIDE:
                scales.add(op.arguments[1])
            if isinstance(op,Launch) and op.kernel==PRODUCT:
                panels.add(op.arguments[0])
                scales.add(op.arguments[1])
    for v in sorted(panels,key=lambda x:(x.owner,x.allocation)):
        native.upload(v,bytes(v.size))
    for v in sorted(scales,key=lambda x:(x.owner,x.allocation)):
        native.upload(v,struct.pack("<32f",*([127.]*32)))

def transform(steps,capacities,terms=6,panel=2048,*,require_change=True,full_depth=False):
    require(terms in (6,9) and type(panel) is int and panel>0 and not panel%64,"invalid stack policy")
    caps=dict(capacities)
    scratch=1+max(i for _,i in caps)
    changed=0
    def reserve(pd,index,size):
        slot=scratch+index
        caps[pd,slot]=max(caps.get((pd,slot),0),size)
        return View(pd,slot,0,size)
    def lower(step):
        nonlocal changed
        cmds=list(step.commands)
        live={}
        groups={}
        for i,op in enumerate(cmds):
            if isinstance(op,Copy):
                live.pop(op.destination.owner,None)
            if not isinstance(op,Launch):
                continue
            pd=op.owner
            check_launch(op,op.kernel,capacities)
            if op.kernel==TRIPLE:
                live[pd]=i
                groups[i]=[]
            elif op.kernel==FC:
                require(pd in live and op.arguments[-1]==6 and i+1<len(cmds),"missing encoder or reduction")
                groups[live[pd]].append(i)
            elif op.kernel!=SIX:
                live.pop(pd,None)
        for enc,products in groups.items():
            op=cmds[enc]
            x,stats,hi,lo,tail,meta,k,m,physical=op.arguments
            pd=op.owner
            require(products and physical==32 and hi.size==32*k and
                    (lo,tail)==tuple(replace(hi,offset=hi.offset+i*hi.size) for i in (1,2)),"invalid code span")
            depth_panel=k if full_depth else panel
            f,res=divmod(k,depth_panel)
            # All consumers of this activation must agree on its layout.
            if m!=1 or res or f not in (1,3) or any(cmds[i].arguments[5]*3*f>131072 for i in products):
                continue
            a=reserve(pd,2+k//64 if full_depth else (2 if f==1 else 3),32*depth_panel)
            unit=reserve(pd,1,128)
            codes=[replace(a,offset=i*k,size=k) for i in range(3)]
            cmds[enc]=Launch(pd,TRIPLE,(x,stats,*codes,meta,k,1,1))
            check_launch(cmds[enc],TRIPLE,caps)
            for i in products:
                act,md,w,buf,mp,n,depth,t=cmds[i].arguments
                last=cmds[i+1]
                require(act==replace(hi,size=3*hi.size) and md==replace(meta,size=192)
                        and depth==k and mp==physical and w.size==3*n*k+192 and
                        isinstance(last,Launch) and last.kernel==SIX and last.owner==pd and
                        last.arguments[-1]==n and last.arguments[:6]==tuple(
                            replace(buf,offset=buf.offset+384+4*mp*n*j,size=4*mp*n) for j in range(6)),
                        "invalid shared activation or product layout")
                pitch=3*f*n
                out=reserve(pd,0,64+4*mp*pitch)
                p=Launch(pd,PRODUCT,(a,unit,replace(w,size=3*n*k),out,3,f,32,pitch,depth_panel,1))
                scales=replace(w,offset=w.offset+3*n*k,size=192)
                r=Launch(pd,REDUCE,(replace(out,offset=64,size=out.size-64),md,scales,last.arguments[-2],n,f,terms))
                check_launch(p,PRODUCT,caps)
                check_launch(r,REDUCE,caps)
                cmds[i:i+2]=[p,r]
                changed+=1
        return replace(step,commands=tuple(cmds))
    result=tuple(map(lower,steps))
    require(changed or not require_change,"no eligible stacked operation")
    return result,caps
