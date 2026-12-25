# SPDX-License-Identifier: Apache-2.0
"""Read-only cost annotation on the original MAIN67 query. No cache or issue path."""
from dataclasses import dataclass
from struct import pack
from . import kl1_iq_blocks as multi
from .portfolio import check, digest, pin

prog=multi.cb.prog
# Native96 IQ58 ABI order. Device operands only. Host writes X,C and both status
# regions, then reads status and Y. The initial diagnostic write touches all 20.
CONSTANTS=(4,5,12,13)
MODES=('rwww','rrw','rrw','rrw','rrw','rrrw','rrw','rrrw')


@dataclass(frozen=True)
class Traffic:
    reads: tuple
    writes: tuple
    decodes: int
    constants: int


def traffic(block,regions,origin,stream,words):
    """Count *declared* B-operand spans, not bus traffic. Input from reference()."""
    check(len(regions)==20 and len(block.sizes)==20 and
          0<stream[0]<2048 and 14*stream[0]<=len(words)<=20*stream[0] and
          prog.sha(pack('<%dQ'%len(words),*words))==stream[1],'command identity')
    span=[]
    cursor=0
    for (allocation,start,n,cap),size in zip(regions,block.sizes,strict=True):
        check(all(type(v) is int for v in (allocation,start,n,cap)) and
              allocation==regions[0][0]>0 and cap==regions[0][3] and
              start==origin+cursor+256 and 0<n==size,'layout')
        span.append((start-origin,start-origin+n))
        cursor+=(n+767)&~255
    check(cursor==block.size and 0<=origin<=cap-cursor,'guarded end')
    reads,writes=[0]*20,[0]*20
    at=decodes=0
    for _ in range(stream[0]):
        check(at+2<=len(words),'short command')
        role,n=words[at:at+2]
        at+=2
        check(type(role) is int and 0<=role<len(MODES),'role')
        modes=MODES[role]
        check(n==len(modes)+(1 if role==3 else 2) and at+3*n<=len(words),'arity')
        decodes+=role in (4,6)
        for j in range(n):
            kind,pos,length=words[at:at+3]
            at+=3
            if j>=len(modes):
                check(kind==2 and 0<=pos<2**32 and length==0,'scalar')
                continue
            check(kind==1 and pos%256==0 and length>0,'view')
            i=next((k for k,(lo,hi) in enumerate(span) if lo<=pos and pos+length<=hi),None)
            check(i is not None,'unmapped operand')
            (reads if modes[j]=='r' else writes)[i]+=length
    check(at==len(words) and decodes==2*len(block.bank),'decode count')
    check(tuple(i for i,v in enumerate(writes) if not v)==(0,1,*CONSTANTS)
          and all(reads[i] for i in CONSTANTS),'unexpected persistent role')
    for i in (4,12):
        check(reads[i]*len(block.bank)==block.sizes[i]*(len(block.bank)+8*block.m)
              and reads[i+1]==block.sizes[i+1]*len(block.bank)
              and writes[i+5]==block.sizes[i+5]*len(block.bank),'single decode slot')
    return Traffic(tuple(reads),tuple(writes),decodes,sum(block.sizes[i] for i in CONSTANTS))


@dataclass(frozen=True)
class Boundary:
    key: str
    application: str
    sequence: int
    spans: tuple
    decodes: int


@dataclass(frozen=True)
class Audit:
    identity: str
    blocks: tuple
    peak: int
    diagnostic: tuple
    cold: tuple
    capacity: int

    price=None
    dispatch=False


def query(a,blocks,records,**owner):
    """Return the unchanged original pair plus accounting, or its original miss.
    The existing owner must authenticate all arguments. Nothing is consumed.
    """
    pair=multi.query(a,blocks,records,**owner)
    if pair is None:return None
    seq,wire=pair
    pool=a['pool']
    check(seq.price is None and seq.peak<=a['parent'].capacity,'physical budget')
    info=[]
    const=0
    for b,r,(_,words,_) in zip(seq.blocks,seq.records,wire,strict=True):
        s=r.state
        use=traffic(b,s.regions,pool.origin,s.stream,words)
        # Exclude per-call activations, outputs, ticket number and application.
        # Include installed packed bytes AND unpacked slice, role and table identity.
        spans=tuple((s.regions[i][1],s.regions[i][2]) for i in CONSTANTS)
        key=digest(('iq69:B',a['model'],a['hardware'],a['backend'],a['parent'],
                    a['search'].source,a['search'].schedule53.REGIONS['moe'],
                    a['formats'],a['desc'],a['budget'],pool,owner['nomination'],
                    s.session,s.inventory,s.slot,s.images,s.domain,s.code_bytes,s.allocations,
                    s.stream,s.regions,r.source.length,r.source.spans,r.source.installed,
                    tuple((e,a['slices'][e]) for e in b.bank),
                    tuple((i,r.source.gold[i]) for i in CONSTANTS)))
        info.append(Boundary(key,r.approved.application,s.sequence,spans,use.decodes))
        const+=use.constants
    total=sum(b.size for b in seq.blocks)
    m=a['parent'].rows
    check(seq.h2d==total+10752*m and seq.d2h==2*total+10496*m,'diagnostic drift')
    return pair,Audit(seq.identity,tuple(info),seq.peak,(seq.h2d,seq.d2h),
                      (const+10752*m,10496*m),pool.capacity)


def boundary(previous,current,*,completed,writes,live,failed=False):
    """Counterfactual H2D bytes saved only at one whole-callback boundary.

    completed is the previous whole identity AFTER successful parent closeout
    (same live Session, wait + status + all checks). writes is the complete
    intervening journal of (absolute pool offset, bytes) on this reservation.
    Unknown is None. Never use this estimate to skip verification or transfers.
    """
    check(failed is False,'terminal owner failure')
    if previous is None or current is None or live is not True or writes is None:return 0
    if not pin(completed) or completed!=previous.identity or completed==current.identity:return 0
    a,b=previous.blocks[-1],current.blocks[0]
    if (a.key!=b.key or a.sequence+1!=b.sequence or a.spans!=b.spans or
            previous.capacity!=current.capacity or
            {v.application for v in previous.blocks}&{v.application for v in current.blocks}):
        return 0
    check(type(writes) is tuple,'journal')
    clean=True
    for pos,n in writes:
        check(type(pos) is int and type(n) is int and n>0 and
              0<=pos<=current.capacity-n,'write range')
        if any(pos<start+length and start<pos+n for start,length in b.spans):
            clean=False
    return sum(n for _,n in b.spans) if clean else 0
