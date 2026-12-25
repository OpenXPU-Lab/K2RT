# SPDX-License-Identifier: Apache-2.0
"""Same callback and row order. Only merge adjacent 16-row Native17 tickets."""
from collections import Counter
from dataclasses import dataclass
from itertools import chain

def require(ok, why):
    if not ok: raise ValueError(why)

@dataclass(frozen=True,slots=True)
class Ticket:
    first:int
    rows:int
    groups:tuple
    singles:int
    @property
    def launches(self):
        return 36*self.rows - sum(x*y for x,y in zip(self.groups,(8,20,44,92)))
    @property
    def project(self):
        return self.launches//2-self.rows
    @property
    def reads(self):
        return self.singles+sum(self.groups)
    @property
    def peak(self):
        # Match actual checked range endpoints. Shared scratch per width only for compact 32.
        return (62664192 if self.rows==32 else 53452288)+sum(
            (81920+405952*width)*(int(n>0) if self.rows==32 else n)
            for n,width in zip(self.groups,(4,8,16,32)))

def ticket(rows,first,count):
    counts=Counter(chain.from_iterable(rows[first:first+count]))
    g=tuple(sum(int(bool(n&w)) for n in counts.values()) for w in (4,8,16,32))
    t=Ticket(first,count,g,sum(n%4 for n in counts.values()))
    require(sum(g)<=64 and t.peak<=109051904,'capacity')
    return t

def plan(rows,minimum=8):
    require(1<=len(rows)<=4096 and all(len(r)==8 and len(set(r))==8 and
        all(type(x) is int and 0<=x<256 for x in r) for r in rows),'Top8')
    require(minimum in (None,8,16,32,64),'policy')
    base=[];i=0
    while i<len(rows):
        n=min(16,len(rows)-i)
        if i+32<=len(rows) and ticket(rows,i,32).groups[-1]:n=32
        base.append(ticket(rows,i,n));i+=n
    if minimum is None:return base
    out=[];i=0
    while i<len(base):
        l=base[i]
        if i+1<len(base) and l.rows==base[i+1].rows==16:
            r=base[i+1]
            t=ticket(rows,l.first,32)
            require(t.groups[-1]==0 and t.reads<=l.reads+r.reads,'ownership')
            if t.project<=498 and t.launches+minimum<=l.launches+r.launches:
                out.append(t);i+=2;continue
        out.append(l);i+=1
    return out

def metrics(tickets):
    counts=[sum(t.groups[i] for t in tickets) for i in range(4)]
    return dict(rows=sum(t.rows for t in tickets),launches=sum(t.launches for t in tickets),
                waits=4*len(tickets),groups=counts,scalar=sum(t.singles for t in tickets),
                job_reads=sum(t.reads for t in tickets),work_end=max(t.peak for t in tickets),
                max_project=max(t.project for t in tickets))
