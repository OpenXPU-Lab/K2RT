"""Batched three-plane INT8. Stack weight planes and submit three FCs."""
from dataclasses import replace
from hashlib import sha256
from .matrix import FC,SIX,kernel,require
from .commands import U32,View,Launch,check_launch

BIN="1637fefdc78f417999a27d240b451ca3c69bd7734aabfdc90d43861ee9ab51f7"
ELF="6ea3b6fda1e2f59b23cb784c412463cf6def8f8febf7e78130d2aa3ad042a778"

def spans(a):
    p,f,m,width,k,t=a
    require(p in (2,3) and (f,m,t) in ((1,32,3),(1,96,1)) and 0<width<=131072 and width%(32*p)==0
            and 0<k<=16384 and not k%64 and width*k<=0x7fffffff,"invalid wide FC")
    return t*m*k,128,width*k,t*(m*width*4+64)

def output(a):
    n,m,t=a
    require(0<n*3<=131072 and n%32==0 and 1<=m<=32 and t in (6,9),"invalid wide reduction")
    return 3*32*3*n*4,192,192,m*n*4

PRODUCT=replace(FC,kinds=FC.kinds+(U32,U32),pointer_spans=spans)
REDUCE=kernel("k2rt_wide_sum",4,3,output)

def image(directory):
    data=(directory/"wide.bin").read_bytes()
    require(len(data)==3040 and sha256(data).hexdigest()==BIN and
            sha256((directory/"wide.elf").read_bytes()).hexdigest()==ELF,"wide image")
    return {REDUCE.symbol:(dict(sha256=BIN,elf_sha256=ELF,payload_bytes=len(data),pc=0),data)}

def transform(steps,capacities,terms,*,require_change=True):
    require(terms in (6,9),"wide contract")
    caps=dict(capacities)
    slot=1+max(i for _,i in caps)
    changed=0
    def lower(step):
        nonlocal changed
        cmds=list(step.commands)
        for i,op in enumerate(cmds):
            if not isinstance(op,Launch) or op.kernel!=FC:
                continue
            check_launch(op,FC,capacities)
            pd=op.owner
            a,meta,w,buf,mp,n,k,t=op.arguments
            require(i+1<len(cmds) and t==6 and mp==32 and n>0,"expected plane products")
            last=cmds[i+1]
            require(isinstance(last,Launch) and last.kernel==SIX and last.owner==pd,"expected matching sum")
            check_launch(last,SIX,capacities)
            m,rem=divmod(last.arguments[-1],n)
            require(1<=m<=mp and not rem and w.size==3*n*k+192 and
                    last.arguments[:6]==tuple(replace(buf,offset=buf.offset+384+4*mp*n*j,size=4*mp*n)
                                               for j in range(6)),"bad product layout")
            if m==1 or n*3>131072 or n*k*3>0x7fffffff:
                continue
            size=3*(64+4*mp*n*3)
            caps[pd,slot]=max(caps.get((pd,slot),0),size)
            caps[pd,slot+1]=128
            out=View(pd,slot,0,size)
            unit=View(pd,slot+1,0,128)
            fc=Launch(pd,PRODUCT,(a,unit,replace(w,size=3*n*k),out,3,1,mp,3*n,k,3))
            y=last.arguments[-2]
            r=Launch(pd,REDUCE,(replace(out,offset=192,size=size-192),meta,
                                 replace(w,offset=w.offset+3*n*k,size=192),y,n,m,terms))
            check_launch(fc,PRODUCT,caps)
            check_launch(r,REDUCE,caps)
            cmds[i:i+2]=[fc,r]
            changed+=1
        return replace(step,commands=tuple(cmds))
    result=tuple(map(lower,steps))
    require(changed or not require_change,"no eligible wide operation")
    return result,caps

def join_rows(steps, caps):
    """Elide two weight traversals by treating the three activation planes as rows.

    Only valid for the unit-scale intermediate, whose per-call maxima are
    scratch. Keep the last scale slot and the entire FP32 result at the
    same addresses. Reduction and the independent input scales stay live.
    """
    from . import merge7, rect, stacked
    from .commands import Copy, overlaps
    # These slots contain two discarded XDNN maxima. Even a read in a
    # different step would make the rewrite unsafe across resident replay.
    steps = tuple(steps)
    headers = {}
    writes = set()
    for phase, step in enumerate(steps):
        for i, op in enumerate(step.commands):
            # A subsequent short-row merged projection can reuse this
            # allocation. Its immediate reducer reads freshly written FP32
            # products starting at +64, never the old maxima.
            if isinstance(op, Launch) and op.kernel == stacked.PRODUCT:
                check_launch(op, stacked.PRODUCT, caps)
                dst = op.arguments[3]
                pair = step.commands[i+1:i+2]
                if (pair and isinstance(pair[0], Launch) and pair[0].owner == op.owner
                        and pair[0].kernel == merge7.REDUCE and
                        pair[0].arguments[0] == replace(dst, offset=dst.offset+64, size=dst.size-64)):
                    check_launch(pair[0], merge7.REDUCE, caps)
                    writes.update(((phase, i, 3), (phase, i+1, 0)))
            if not isinstance(op, Launch) or op.kernel != PRODUCT:
                continue
            check_launch(op, PRODUCT, caps)
            if op.arguments[-1] != 3:
                continue
            out = op.arguments[3]
            pair = step.commands[i+1:i+2]
            require(pair and isinstance(pair[0], Launch) and pair[0].owner == op.owner and
                    pair[0].kernel in (REDUCE, merge7.REDUCE, rect.REDUCE) and
                    pair[0].arguments[0] == replace(out, offset=out.offset+192, size=out.size-192),
                    "unpaired wide reduction")
            check_launch(pair[0], pair[0].kernel, caps)
            headers.setdefault((out.owner, out.allocation), set()).add(replace(out, size=128))
            writes.add((phase, i, 3))
    def protect(v):
        if isinstance(v, View):
            require(not any(overlaps(v, h) for h in headers.get((v.owner, v.allocation), ())),
                    "observable wide maxima")
    for phase, step in enumerate(steps):
        for v in step.io.values():
            protect(v)
        for i, op in enumerate(step.commands):
            if isinstance(op, Copy):
                protect(op.source)
                protect(op.destination)
            elif isinstance(op, Launch):
                for slot, v in enumerate(op.arguments):
                    if (phase, i, slot) not in writes:
                        protect(v)
    changed = 0
    def lower(step):
        nonlocal changed
        cmds = list(step.commands)
        for i, op in enumerate(cmds):
            if not isinstance(op, Launch) or op.kernel != PRODUCT:
                continue
            check_launch(op, PRODUCT, caps)
            a, unit, w, out, planes, folds, rows, n, k, terms = op.arguments
            if (folds, rows, terms) != (1, 32, 3):
                continue
            require(out.size == 192 + 96*n*4, "wide scratch extent")
            dst = replace(out, offset=out.offset + 128, size=out.size - 128)
            merged = Launch(op.owner, PRODUCT, (a, unit, w, dst, planes, 1, 96, n, k, 1))
            check_launch(merged, PRODUCT, caps)
            cmds[i] = merged
            changed += 1
        return replace(step, commands=tuple(cmds))
    result = tuple(map(lower, steps))
    require(changed, "no eligible wide rows")
    return result
