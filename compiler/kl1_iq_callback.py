# SPDX-License-Identifier: Apache-2.0
"""Check the original IQ58 Registry's chosen blocks, never partition or dispatch."""
from dataclasses import dataclass
from math import isfinite
from struct import iter_unpack
from . import kl1_iq as iq, kl1_iq_program as prog, kl1_iq_evidence as ev
from .portfolio import check, digest, pin


@dataclass(frozen=True)
class Block:
    row: int
    m: int
    wide: int
    bank: tuple
    sizes: tuple
    size: int


@dataclass(frozen=True)
class Offer:
    reason: str
    blocks: tuple = ()
    proposal: object = None   # existing Evidence only. Never an approval or price.


def component(work, comparison):
    """Portfolio and placement must select the same offer on the measured region."""
    study=comparison.study
    check(study.kind=='chain' and study.region.rows==4 and study.region.sample=='callback',
          'component')
    plan=iq.compile_region(work,study.region,comparison,lambda *_:None)
    placement=iq.place(work,comparison)
    check(len(placement.timeline)==1 and placement.timeline[0].choice.offer==plan.offers[0]
          and placement.finish_ns==plan.score_ns,'component placement')
    return plan.record()


def project(ids, formats, row=0):
    """Describe a supplied interval. No search over partition boundaries."""
    check(type(ids) is tuple and len(ids)%8==0 and 4<=len(ids)//8<=32 and
          type(row) is int and 0<=row<=64-len(ids)//8 and
          all(type(i) is int and 0<=i<256 for i in ids) and
          all(len(set(ids[i:i+8]))==8 for i in range(0,len(ids),8)),'interval')
    r=prog._route(ids)
    sizes=tuple(prog.layout(r,formats).values())
    return Block(row,r.rows,sum(len(g)==4 for _,g in r.jobs),r.experts,
                 sizes,sum((n+767)&~255 for n in sizes))


def review(a, blocks, *, state=None, source=None, application=None, approved=None):
    """a is the original compile_block argument map with packed live callback inputs.
    blocks mirrors Registry.choose verbatim. Empty means original path.
    Errors after entering the owner must never be translated to a miss.
    """
    p=a['parent']
    check(type(a['protected']) is frozenset and len(a['protected'])==17 and
          p.protected==a['protected'],'original registration')
    if p.layer in p.protected:return Offer('protected')
    if a['plain'] is not True:return Offer('policy')
    f=a['formats']
    if f not in (('IQ2_S','IQ2_S'),('IQ2_S','IQ3_XXS'),('IQ3_XXS','IQ3_XXS')) or (
            'IQ3_XXS' in f and a.get('allow_xxs') is not True):
        return Offer('format')
    if not 4<=p.rows<=64 or not 8<=p.experts<=256:return Offer('shape')
    pool=a['pool']
    check(p.epoch==pool.generation and p.reservation==pool.reservation,'stale owner')
    raw,c,x=a['ids'],a['coeff'],a['x']
    check(all(type(v) is bytes for v in (raw,c,x)) and len(raw)==len(c)==32*p.rows and
          len(x)==8192*p.rows,'callback spans')
    ids=tuple(i for i, in iter_unpack('<i',raw))
    check(all(0<=i<p.experts for i in ids) and
          all(isfinite(v) for data in (x,c) for v, in iter_unpack('<f',data)),'invalid input')
    if not prog._eligible(raw,c,x,p.experts):return Offer('eligibility')
    if not blocks:return Offer('registry-miss')
    check(type(blocks) is tuple,'registry blocks')
    offset=0
    result=[]
    for b in blocks:
        check(type(b) is Block and type(b.m) is int and 4<=b.m<=32 and
              b.row==offset and b.row+b.m<=p.rows,'interval coverage')
        local=ids[8*offset:8*(offset+b.m)]
        expected=project(local,f,offset)
        check(digest(b)==digest(expected) and b.wide>0,'registry disagreement')
        r=prog._route(local)
        calls=dict(prog.schedule(r))
        check(calls['A']<2048 and calls['B']==calls['A']-6*b.wide and
              sorted(r.positions())==list(range(8*b.m)),'order')
        if b.size>p.capacity:return Offer('capacity')
        jobs=tuple((e,tuple(slot+8*offset for slot in slots)) for e,slots in r.jobs)
        result.append((b,jobs,calls['A'],calls['B']))
        offset+=b.m
    check(offset==p.rows,'partial callback')
    whole=tuple(result)
    if len(blocks)!=1:return Offer('multi-block-review',whole)
    b=blocks[0]
    if b.bank!=a.get('bank') or set(b.bank)!=set(a.get('slices',{})):
        return Offer('registration',whole)
    if source is None or not pin(a.get('oracle')):return Offer('missing-oracle',whole)
    if state is None or application is None or not a.get('approved') or approved is None:
        return Offer('no-parent-record',whole)
    if a['comparison'].study.region.formats!=f:return Offer('component-format',whole)
    decision=component(a['work'],a['comparison'])
    candidate=ev.propose(a,decision,state,source,application)
    if candidate is None:return Offer('preflight-miss',whole)
    check(ev.compare(candidate,approved)==candidate.key,'parent comparison')
    return Offer('verify-only',whole,candidate)
