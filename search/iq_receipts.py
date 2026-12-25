# SPDX-License-Identifier: Apache-2.0
"""Original M8 pair, M4 chain and diagnostic receipt adapter. The caller authenticates each envelope, index, inputs and program first.
Functions take the original verifiers as dependencies. No reimplementation of admission or runtime.
"""
from compiler.portfolio import check, digest, pin
from compiler.kl1_iq import DIMS
from . import iq as catalog, iq_chain

NATIVE='c9ba3811e6b3291143d6a2f835883aab22db8b3281142ba901548bfe0a80c304'

def accept(record, receipts, *, source, index, protocol=None, location=None):
    """Use the original chain verifier by default.

    The parent supplies the connected pair or diagnostic verifier for other
    families. The independent process and lease checks remain mandatory.
    """
    s,=catalog.extract([record], source=source).values()
    if protocol is None:
        check(s.kind == 'chain', 'missing external verifier')
        protocol = iq_chain
    n=len(receipts)
    skip=2 if s.kind=='pair' else 0
    check(n-skip in (1,2) and (s.kind!='fold2' or n==1),'prefix')
    ids=tuple(z['window'] for z in receipts)
    check(len(set(ids))==n and all(map(pin,ids)),'duplicate window')
    for z in receipts:
        check(z['source']=='hardware' and z['native']==NATIVE and z['receipt_verified'] is True and
              z['pid_verified'] is True and z['exit_ok'] is True and z['profile'] is False and
              type(z['pd']) is int and z['pd']==0 and type(z['other_launches']) is int
              and z['other_launches']==0 and type(z['elapsed_ns']) is int and z['elapsed_ns']>0,'lease')
    used=receipts[skip:]
    check([digest(['program',z['files']]) for z in used]==record['packages'][:n-skip],'program')
    if s.kind=='pair':
        k,_=DIMS[s.region.role]
        check(type(location) is int,'prior locator')
        result=protocol.gate(index,location,k,receipts)
    elif s.kind=='chain':
        check(len(index)==n and tuple(index[0]['formats'])==s.region.formats and index[0]['m']==s.region.rows
              and digest(['oracle',index[0]['gold']['dy']])==s.region.oracle,'expert')
        result=protocol.review(index,receipts)
    else:
        z=used[0]
        check(z['files']==index['manifest'] and z['tar']==index['tar'] and z['image_admitted'] is True
              and z['parent_verified']==index['parent'] and z['elapsed_ns']>=sum(z['doc']['diagnostic_ns']),
              'fold prerequisites')
        result=protocol.verify(s.region.formats[0],z['doc'],z['audit'],z['postclose'],index['pair']['loader_bytes'])
        check(result['performance_feedback'] is False,'fold scope')
    paired=len(used)==2
    checked=dict(study=s.key,mode='paired' if paired else 'precision',pd=0,windows=ids[skip:],
                 differences=0,closed=True,profile=False,output=s.region.oracle,source='hardware',
                 gate=digest((receipts,result)),envelope=digest(receipts),verified=True)
    if paired:
        events=[(a,t) for a,_,_,t in used[-1]['doc']['phases'][int(s.kind=='pair'):]]
        calc=catalog.effect(s,events)
        check(calc['median_ns']==result['median_ns'] and calc['deltas']==result[
            'signed_pair_ns' if s.kind=='pair' else 'signed_ns'],'time reconciliation')
        checked.update(verified_calls=len(events),events=events)
    return s,checked

def project(s,checked,receipts,rows):
    """rows is the outer verifier's complete authenticated mapping, including all prior leases."""
    ids=tuple(z['window'] for z in receipts)
    check(checked['envelope']==digest(receipts) and
          checked['events']==[(a,t) for a,_,_,t in receipts[-1]['doc']['phases'][int(s.kind=='pair'):]]
          and len(set(ids))==len(ids)==(4 if s.kind=='pair' else 2) and
          tuple(checked['windows'])==ids[-2:] and checked['mode']=='paired','coverage')
    cohort=set()
    for z in receipts:
        x=rows[z['window']]
        check(type(x['pd']) is int and x['pd']==0 and x['budget_bytes']==64<<20
              and type(x['budget_bytes']) is int and type(x['peak_mib']) in (float,int)
              and 0<x['peak_mib']<=64 and x['manifest']==z['files']
              and type(x['issues']) is int and x['issues']==z['doc']['counters']['launches'],'witness')
        scope=tuple(x[k] for k in ('hardware','boot','cohort','environment'))
        check(all(map(pin,scope)),'cohort')
        cohort.add(scope)
    check(len(cohort)==1,'environment drift')
    return catalog.feedback(s,checked,dict(hardware_verified=True,resident=True,backend=s.artifact,
        inventory=s.structure,hardware=digest(next(iter(cohort))),pd=0,windows=ids[-2:],
        authenticated=digest(checked),reserved=64<<20))
