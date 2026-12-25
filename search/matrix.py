# SPDX-License-Identifier: Apache-2.0
"""Bridge exact Stack projections to standalone MAIN55. Never set a process environment."""
from dataclasses import dataclass

from compiler.kl1_dense import Projection
from compiler.kl1_q4_split import chunks
from .stack import Trace
from compiler.portfolio import check, digest, pin


@dataclass(frozen=True)
class Probe:
    model: str
    projection: Projection

    def identity(self, route, artifact):
        p = self.projection
        check(pin(self.model) and pin(artifact) and type(p) is Projection and
              p.arithmetic == 'v7-dual-a8', 'standalone PP inputs')
        shape = [p.k,p.n,p.m]
        route.geometry(shape)
        source = dict(model=self.model,weight=p.weight,activation=p.activation,cpu=p.oracle)
        return dict(shape=shape,artifact=artifact,input_sha=digest(source),generation=route.seed)


def extract(trace, route):
    """Retain every occurrence. Never reuse a CPU result as the native reference."""
    check(type(trace) is Trace and pin(trace.model) and len(trace.widths)==len(trace.receipts)
          and all(map(pin,trace.receipts)), 'expected collected trace')
    result = {}
    for call in trace.calls:
        probe = Probe(trace.model,call.projection)
        p = call.projection
        check(p.arithmetic == ('v7-k32' if p.m==1 else 'v7-dual-a8'),'foreign arithmetic')
        why = ('decode' if p.m==1 else 'width' if p.m not in route.MODES else
               'geometry' if (p.k,p.n) not in route.DIMS else None)
        key = digest(probe)
        record = result.setdefault(key,dict(probe=probe,excluded=why,occurrences=[]))
        record['occurrences'].append((trace.receipts[call.request],call.layer,call.role,call.position))
    return result


def _guarded(n):
    return (n+255)//256*256+512


def dense_plan(p, extra):
    """k2rt_dense_plan_v1 under the isolated simple/Wave102 MAIN55 contract."""
    check(type(p) is Projection and type(extra) is int and 0 <= extra <= p.k*p.n
          and extra % 256 == 0,'placement bytes')
    raw,x,y = p.sizes()
    wave = ((p.n//256*(p.k//32)+119)//120)*524288 if p.k >= 4096 else 0
    packed = max(raw,wave) + extra
    return dict(raw_q4_bytes=raw,packed_weight_bytes=packed,input_bytes=x,output_bytes=y,
                min_arena_bytes=sum(map(_guarded,(packed,x,y))))


def _crosscheck(route, p, choice):
    panels = choice['panels']
    widths = chunks(p.k,p.n,route.L3)
    check(widths and tuple(a['cols'] for a in panels)==widths and
          all((a['first'],a['fc'],a['bytes']) == (sum(widths[:i]),[2*p.m,w,p.k],w*p.k)
              for i,(a,w) in enumerate(zip(panels,widths,strict=True))), 'panel coverage')
    check(choice['deploy'] is False and choice['schedule']['semantic']=='ordered'
          and choice['extra_bytes']==sum(a['bytes'] for a in panels if a['placement']!='o'),
          'movement or arithmetic')


def propose(route, probe, artifact, *, hardware, observations=(), authenticated=frozenset()):
    """Recompute MAIN55 history. Inputs are independently authenticated component records.
    No price, session permission or graph claim is returned. route.init(repo) runs in
    the dedicated offline adapter, never in the serving process.
    """
    check(type(probe) is Probe and pin(hardware) and type(observations) is tuple,'probe identity')
    ident = probe.identity(route,artifact)
    p = probe.projection
    baseline = dense_plan(p,0)
    scope = digest((hardware,ident))
    history = []
    receipts = set()
    oracle = None
    for record in observations:
        check(type(record) is dict and set(record)=={'scope','control','candidate','result'}
              and record['scope']==scope and digest(record) in authenticated,'unreviewed matrix sample')
        choice = route.choose(ident,history)
        check(choice is not None,'observation past frontier')
        _crosscheck(route,p,choice)
        check(digest(record['control'])==digest(baseline) and
              digest(record['candidate'])==digest(dense_plan(p,choice['extra_bytes'])),'native plan drift')
        raw = record['result']
        result = route.analyze(choice,raw)
        check(raw['receipt'] not in receipts and (not history or raw['reference_sha']==oracle),
              'receipt reuse or control drift')
        oracle = raw['reference_sha']
        receipts.add(raw['receipt'])
        history.append({**choice,**result})
    pick = route.choose(ident,history)
    if pick is not None:
        _crosscheck(route,p,pick)
    status = ('pending' if pick else 'hold' if history and history[-1]['status']!='measured'
              else 'complete')
    return dict(scope=scope,state=status,control=baseline,
                candidate=None if not pick else dense_plan(p,pick['extra_bytes']),
                proposal=pick,history=digest(history),count=len(history),
                standalone_only=True,deploy=False,price_ns=None)


def bind_plan(proposal, native, *, scope, frozen, arm, arena_limit):
    """Compare the host's actual shape.plan reply before submitting to the owner."""
    check(pin(frozen) and digest(proposal)==frozen and arm in ('control','candidate') and proposal['state']=='pending'
          and proposal['scope']==scope and proposal['standalone_only'] is True
          and proposal['deploy'] is False and proposal['price_ns'] is None,'component scope')
    check(type(native) is dict and digest(native)==digest(proposal[arm]) and
          type(arena_limit) is int and native['min_arena_bytes']<=arena_limit,'native plan or arena')
    return digest((scope,proposal['proposal']['structure'],arm,native))
