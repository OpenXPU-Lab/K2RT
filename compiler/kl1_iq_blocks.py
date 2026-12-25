# SPDX-License-Identifier: Apache-2.0
"""Whole-callback preflight for existing IQ58 blocks. No claims or submissions."""
from dataclasses import dataclass, replace
from . import kl1_iq_callback as cb
from .portfolio import check, digest, pin

ev=cb.ev


@dataclass(frozen=True)
class Record:
    state: ev.pre.Installed
    source: ev.Source
    approved: ev.Evidence


@dataclass(frozen=True)
class Slot:
    block: int
    local: int    # original row/rank within the block, not expert-sorted
    expert: int
    partial: int  # local packed P index and Down activation index


@dataclass(frozen=True)
class Sequence:
    blocks: tuple
    records: tuple
    slots: tuple       # indexed by global row*8+rank
    calls: tuple       # A/B independently, never added together
    peak: int          # guarded bytes in a single borrowed reservation
    h2d: int           # diagnostic staging included
    d2h: int

    @property
    def waits(self):
        return len(self.blocks)

    @property
    def identity(self):
        return digest(('iq65-ordered-B',self))

    @property
    def price(self):
        return None


def _common(r):
    s=r.state
    return (s.session,s.inventory,s.slot,s.images,s.domain,s.code_bytes,s.allocations,
            r.source.length,r.source.spans)


def prepare(a,blocks,records):
    """Consume Registry.choose output and independent parent records, all or none.

    a has the MAIN64 inputs, but bank/slices cover exactly the live union.
    Each child uses its own approved gold Y. An outer oracle is never split.
    None means pre-claim miss. Invalid evidence raises. No partial result escapes.
    """
    pair=_lower(a,blocks,records)
    return None if pair is None else pair[0]


def _lower(a,blocks,records):
    offer=cb.review(a,blocks)
    if offer.reason not in ('multi-block-review','missing-oracle'):
        return None
    bank=tuple(sorted({e for b in blocks for e in b.bank}))
    if (a.get('bank')!=bank or type(a.get('slices')) is not dict or
            set(a['slices'])!=set(bank) or not a.get('approved') or
            a['comparison'].study.region.formats!=a['formats'] or not records):
        return None
    check(type(records) is tuple and len(records)<=len(blocks),'record count')
    if len(records)<len(blocks):
        return None
    p=a['parent']
    if (a['work'].shared_reserve<p.capacity or a['work'].limits.budget[0]<p.capacity or
            not cb.prog._fits(a['pool'],p,len(a['desc']))):
        return None
    for r in records:
        if r is None:
            return None
        check(type(r) is Record,'record')
        if r.state is None or r.approved is None or r.source is None:
            return None
        check(type(r.state) is ev.pre.Installed and type(r.source) is ev.Source and
              type(r.approved) is ev.Evidence,'owner data')
        if (type(r.source.gold) is not tuple or len(r.source.gold)!=20 or
                not all(map(pin,r.source.gold)) or not pin(r.source.installed)):
            return None
    check(len({r.approved.application for r in records})==len(records),'application replay')
    first=records[0]
    decision=cb.component(a['work'],a['comparison'])
    wire=[]
    slots=[None]*(8*p.rows)
    for i,((b,jobs,_,calls),r) in enumerate(zip(offer.blocks,records,strict=True)):
        check(_common(r)==_common(first) and r.state.sequence==first.state.sequence+i,
              'different owner or nonconsecutive sequence')
        lo,hi=b.row,b.row+b.m
        local=a|dict(parent=replace(p,rows=b.m),oracle=r.source.gold[3],bank=b.bank,
                     slices={e:a['slices'][e] for e in b.bank},
                     ids=a['ids'][32*lo:32*hi],coeff=a['coeff'][32*lo:32*hi],
                     x=a['x'][8192*lo:8192*hi])
        # MAIN63 -> MAIN62 -> original Compiler.compile_block. Comparisons
        # include independent stream, all 20 views and all parent bindings.
        pair=ev._project(local,decision,r.state,r.source,r.approved.application)
        if pair is None:
            return None
        candidate,projection=pair
        ev.compare(candidate,r.approved)
        check(projection['price'] is None and projection['dispatch'] is False and
              projection['scope']=='borrowed-B-verification','verification only')
        wire.append((projection['fields'],projection['words'],
                     cb.prog.sha(local['ids']+local['coeff']+local['x'])))
        check(r.state.stream[0]==calls,'B count')
        at=0
        for e,group in jobs:
            for j in group:
                check(8*lo<=j<8*hi and slots[j] is None,'overlap')
                slots[j]=Slot(i,j-8*lo,e,at)
                at+=1
        check(at==8*b.m,'incomplete scatter')
    check(None not in slots,'missing slot')
    total=sum(b.size for b in blocks)
    counts=tuple(sum(k[arm] for k in offer.blocks) for arm in (2,3))
    return Sequence(blocks,records,tuple(slots),counts,max(b.size for b in blocks),
                    total+10752*p.rows,2*total+10496*p.rows),tuple(wire)


def compare(proposal,expected):
    """Compare to the original parent's authenticated complete ordered record.
    This neither consumes a record nor establishes its provenance or freshness.
    """
    if proposal is None or expected is None:
        return None
    check(type(proposal) is Sequence and pin(expected) and proposal.identity==expected,
          'whole callback conflict')
    return proposal


def review(a,blocks,records,*,expected=None):
    """Parent-facing entry. Never return a child offer on a whole-request miss."""
    if expected is None or not records:
        return None
    return compare(prepare(a,blocks,records),expected)


def query(a,blocks,records,*,expected,session,sequence,slot,resident,nomination):
    """Return (Sequence, ((fields107, wordsB, route_sha256), ...)) or a whole miss.

    Call during parent preparation, before C++ preflight. All keyword-only
    arguments come from the authenticated owner, never the requesting graph.
    resident maps this layer's installed expert IDs to three original slice pins.
    nomination is the digest of the already audited component Comparison.
    This function does not approve, claim, execute, price or cache anything.
    """
    if expected is None or not records or not blocks or resident is None or nomination is None:
        return None
    check(pin(expected) and pin(session) and pin(nomination) and
          type(sequence) is int and 0<sequence<2**64-1-len(blocks) and
          type(slot) is int and 0<=slot<2**32,'current owner')
    check(type(resident) is dict and type(records) is tuple and type(blocks) is tuple
          and len(records)<=len(blocks)<=16,'owner request')
    if len(records)<len(blocks) or any(r is None for r in records):
        return None
    p=a['parent']
    if p.layer in a['protected'] or a['plain'] is not True or not 4<=p.rows<=64:
        return None
    if not a.get('approved') or not a.get('comparison') or not a.get('slices'):
        return None
    check(digest(a['comparison'])==nomination,'foreign component calibration')
    check(all(type(e) is int and 0<=e<p.experts for e in resident),'resident IDs')
    for e,pins in a['slices'].items():
        if e not in resident:
            return None
        check(type(e) is int and resident[e]==pins,'resident slice mismatch')
    for i,r in enumerate(records):
        check(type(r) is Record,'owner record')
        if r.state is None or r.source is None or r.approved is None:
            return None
        check(r.state.session==session and r.state.sequence==sequence+i and
              r.state.slot==slot,'stale target')
    pair=_lower(a,blocks,records)
    if pair is None:
        return None
    compare(pair[0],expected)
    return pair
