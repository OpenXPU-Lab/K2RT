# SPDX-License-Identifier: Apache-2.0
"""Opt-in, serialized host replay. No allocation, scheduling or device authority."""
from collections import OrderedDict
from itertools import groupby
from threading import get_ident
from compiler.portfolio import check, digest
from .iq_gather import (_encode, _finite, _install, _jobs, _proposal, _validate, Replay)


def _scope(b):
    return (b.hardware,b.artifact,b.model,b.layer,b.generation,b.hidden,b.intermediate,
            b.experts,b.formats,b.raw_down,b.resident_n32,b.capacity)


def _rows(project,side,e,weights,tags,inputs,n):
    out = project(side,e,weights,tags,inputs)
    check(type(out) is tuple and len(out)==len(tags),'row count')
    for tag,item in zip(tags,out,strict=True):
        check(type(item) is tuple and len(item)==2 and type(item[0]) is int and
              tag==item[0] and type(item[1]) is bytes and len(item[1])==4*n
              and _finite(item[1]),'row identity')
    return tuple(item[1] for item in out)


class Resident:
    """One owner thread. Providers may borrow weights only until synchronous return."""

    def __init__(self, *, prefetch=False):
        check(type(prefetch) is bool, 'prefetch mode')
        self._prefetch = prefetch
        self._owner = get_ident()
        self._busy = False
        self.clear()

    def _idle(self):
        check(get_ident()==self._owner and not self._busy,'owner busy or foreign')

    def clear(self):
        self._idle()
        self._cache = OrderedDict()
        self._pins = {}
        self._scope = None

    def _check(self,b,a):
        self._idle()
        sizes = _validate(b,a,stream=True)
        check(self._scope is None or self._scope==_scope(b),'resident identity')
        for e,g,d in b.inventory:
            check(self._pins.get(e,(g,d))==(g,d),'same generation weight conflict')
        return sizes

    def proposal(self,b,a):
        sizes = self._check(b,a)
        spec = _proposal(b,a,sizes)['spec']
        spec.update(implementation='host-expert-stream-v1',policy='hits-first-then-id-lru',
                    resident=digest(tuple((e,*self._pins[e]) for e in self._cache)),
                    slots=b.capacity//sum(sizes),staging=b.staging,
                    order='per-expert-gu-swiglu-down-original-rank')
        if self._prefetch:
            spec.update(prefetch='gguf-next-miss-posix-willneed-v1')
        structure = digest(['iq-gather-v1',spec])
        return dict(key='iq5_'+structure[:56],structure=structure,spec=spec,deploy=False)

    def replay(self,b,a,fetch,project,combine,*,encode=None):
        sizes = self._check(b,a)
        shared = b.activation=='shared-q8-k-292'
        check(callable(encode) if shared else encode is None,'encoder contract')
        self._busy = True
        try:
            if self._prefetch:
                from .iq_gguf import _BoundExperts
                check(type(fetch) is _BoundExperts, 'prefetch requires a bound GGUF')
                fetch.prepare_prefetch(b)
            self._scope = _scope(b)
            self._pins.update({e:(g,d) for e,g,d in b.inventory})
            return self._run(b,a,fetch,project,combine,encode,sizes)
        except BaseException:
            self._cache.clear()
            raise
        finally:
            self._busy = False

    def _run(self,b,a,fetch,project,combine,encode,sizes):
        cache = self._cache
        size = sum(sizes)
        groups,output = {},bytearray()
        loads,peak = 0,len(cache)*size
        step = 4*b.hidden
        for first,m in a.intervals:
            ids = a.ids[first*8:(first+m)*8]
            jobs = _jobs(ids,b.widths)
            by_expert = [(e,tuple(slots for _,slots in g))
                         for e,g in groupby(jobs,key=lambda job:job[0])]
            # Stable sort of existing groups. All current hits run before any eviction.
            by_expert.sort(key=lambda item:item[0] not in cache)
            def source(j):
                x = a.x[j*step:(j+1)*step]
                return _encode(encode,x) if encode is not None else x
            x = tuple(source(j) for j in range(first,first+m))
            result = [None]*len(ids)
            for pos,(e,runs) in enumerate(by_expert):
                if e not in cache:
                    if (len(cache)+1)*size>b.capacity:
                        cache.popitem(last=False)
                    cache[e] = _install(b,e,fetch,self._pins,sizes)
                    loads += 1
                    peak = max(peak,len(cache)*size)
                else:
                    cache.move_to_end(e)
                # The stable hits-first order drains hits before any eviction.
                # Hint the next miss once, independently of this expert's run count.
                if self._prefetch and pos+1 < len(by_expert):
                    following = by_expert[pos+1][0]
                    if following not in cache:
                        fetch.prefetch(following)
                for slots in runs:
                    groups[len(slots)] = groups.get(len(slots),0)+1
                    tags = tuple(first*8+i for i in slots)
                    h = _rows(project,0,e,cache[e][0],tags,
                              tuple(x[i//8] for i in slots),b.intermediate)
                    if encode is not None:
                        h = tuple(_encode(encode,v) for v in h)
                    down = _rows(project,1,e,cache[e][1],tags,h,b.hidden)
                    for i,v in zip(slots,down,strict=True):
                        check(result[i] is None,'duplicate slot')
                        result[i] = v
                    del h,down
            check(None not in result,'missing slot')
            for i in range(m):
                row = first+i
                y = combine(row,a.coeff[32*row:32*(row+1)],tuple(result[8*i:8*i+8]))
                check(type(y) is bytes and len(y)==step and _finite(y),'output')
                output.extend(y)
            del result,x
        return Replay(bytes(output),loads,peak,tuple(sorted(groups.items())))
