# SPDX-License-Identifier: Apache-2.0
"""Audit selected V7 placements at the actual owner granularity, without issuing env settings."""
from collections import Counter
from compiler.kl1_model63 import Program, ROLES
from compiler.portfolio import check, digest, pin, vector
from compiler.ir import panels as route

AUTO = 'KUNLUN_HPC54_AUTO'
EVO = 'KUNLUN_HPC55_EVO'
EYE = 17408
RESERVE = 512 << 10  # MAIN56 planning allowance, includes the shared eye; not a measured peak.


def _table(mode,terms):
    check(mode in ('online','auto54','evo55'),'unknown placement')
    check(type(terms) is tuple and len(terms)<=24 and bool(terms)==(mode=='evo55'),'Evo55 descriptors')
    if mode=='auto54':
        terms = ((2048,6144,128,'direct'),(2048,6144,512,'stage'),(2048,6144,1024,'stage'))
    rules = {}
    for k,n,m,token in terms:
        blocks = len(route.geometry([k,n,m]))
        moves = {'direct':'d'*blocks,'stage':'s'*blocks}.get(token,token)
        check(type(moves) is str and len(moves)==blocks and set(moves)<=set('dso')
              and (token in ('direct','stage') or len(set(moves))==2)
              and (k,n,m) not in rules,'invalid, duplicate or noncanonical Evo55 route')
        rules[k,n,m] = moves
    return rules


def placement(program,widths,mode,*,terms=(),loaded=None,visited=None,budget):
    """All-output traversal. loaded must enumerate every layer sharing this provider.
    visited is the subset actually computed, never used to discount loaded weights.
    The parent must independently verify the owner census, settings and each hit.
    """
    check(type(program) is Program and pin(program.model_sha256) and vector(widths,1)
          and max(widths)<=512 and type(budget) is int and budget>=0,'placement input')
    layers = tuple(range(len(program.layers)))
    loaded = layers if loaded is None else loaded
    visited = loaded if visited is None else visited
    for ids,available in ((loaded,layers),(visited,loaded)):
        check(vector(ids) and tuple(sorted(set(ids)))==ids and set(ids)<=set(available),'physical layers')
    rules = _table(mode,terms)
    masks = {}
    parts = {}
    for (k,n,m),path in rules.items():
        parts[k,n] = [units*64*k for _,units in route.geometry([k,n,m])]
        masks[k,n] = masks.get((k,n),0) | sum(1<<i for i,c in enumerate(path) if c!='o')
    extra = {shape:sum(size for i,size in enumerate(parts[shape]) if mask & (1<<i))
             for shape,mask in masks.items()}
    weights,counts = [],Counter()
    loads = stage = direct = online = 0
    for layer in loaded:
        for role,t in zip(ROLES,program.layers[layer].matrices,strict=True):
            k,n = t.shape
            check(t.dtype=='Q4_0' and t.size==k*n//32*18,'V7 role')
            if (k,n) in masks:
                mask = masks[k,n]
                weights.append([layer,role,k,n,mask,extra[k,n]])
                loads += mask.bit_count()
            if layer not in visited:
                continue
            for m in widths:
                path = rules.get((k,n,m))
                if path is None:
                    online += 1
                    continue
                counts[k,n,m] += 1
                for move,b in zip(path,parts[k,n],strict=True):
                    stage += b if move=='s' else 0
                    direct += b if move=='d' else 0
    if mode=='evo55':
        check(set(counts)==set(rules),'unused or absent Evo55 descriptor')
    planned = [dict(pd=0,k=k,n=n,m=m,tiles=route.geometry([k,n,m])[0][1],
                    path=rules[k,n,m].ljust(2,'-'),bytes=extra[k,n],count=count)
               for (k,n,m),count in sorted(counts.items())]
    tail = sum(row[-1] for row in weights)
    reserve = RESERVE if tail else 0
    reason = ('resident budget' if tail+reserve>budget else
              'no matching cache calls' if mode!='online' and not counts else None)
    return dict(program=program.signature,widths=list(widths),loaded=list(loaded),visited=list(visited),
                mode=mode,terms=[list(x) for x in terms],weights=weights,expected=planned,
                tail_bytes=tail,eye_bytes=EYE if tail else 0,reserve=reserve,extra_bytes=tail+reserve,
                upload_dq=loads,upload_waits=len(weights)+int(bool(tail)),online_calls=online,
                staged_payload=stage,direct_payload=direct,budget=budget,reason=reason,
                peak_bytes=None,price_ns=None,dispatch=False,deploy=False)


def cold(program,widths,**options):
    """Common55 exact-width root experiments. No rounding a tail up to the next mode."""
    yield placement(program,widths,'online',**options)
    yield placement(program,widths,'auto54',**options)
    shapes = {t.shape for l in program.layers for t in l.matrices}
    for k,n in sorted(shapes.intersection(route.DIMS)):
        for m in sorted(set(widths).intersection(route.MODES)):
            for move in ('direct','stage'):
                yield placement(program,widths,'evo55',terms=((k,n,m,move),),**options)


def historical(program,widths,calibrate,calibration,*,requests,budget):
    """Use the original MAIN56 census and kl1_resident.nominate for a registered full traversal."""
    c = calibrate.inventories().get(program.model_sha256)
    check(c and (c['header'],c['size'])==(program.header_sha256,program.file_bytes),'unregistered cohort')
    counts = Counter(t.shape for l in program.layers for t in l.matrices)
    census = calibrate.validated_census(c)
    check(counts=={k:v for k,v in census.items() if k in route.DIMS},'resident inventory drift')
    plan = calibrate.compile_for(c,widths,requests,budget,calibration)
    terms = []
    if plan['nomination']:
        for row in plan['nomination']['selections']:
            k,n = row['k'],row['n']
            check(row['distinct']==counts[k,n],'charge every loaded weight')
            for m,count,name,_,_ in row['uses']:
                check(count==counts[k,n]*widths.count(m),'historical call multiplicity')
                if name!='online':
                    terms.append((k,n,m,name))
    job = placement(program,widths,'evo55' if terms else 'online',terms=tuple(terms),budget=budget)
    check(job['expected']==plan['expected'] and
          (not plan['nomination'] or job['extra_bytes']==plan['nomination']['extra_bytes']),
          'kl1_resident panel union differs')
    return dict(job,archive=digest(plan),source_receipts=plan['source_receipts'])


def audit(plan,receipt,approved,*,calibrate,lines=()):
    """An independent owner signs actual weight-level allocations and the original trace digest."""
    check(not plan['reason'] and pin(approved) and digest(receipt)==approved,'unreviewed placement')
    lines = list(lines)
    check(set(receipt)=={'plan','weights','shared','reserved_extra','hits','fallbacks','trace','closed'}
          and receipt['plan']==digest(plan) and digest(receipt['weights'])==digest(plan['weights'])
          and receipt['trace']==digest(lines) and receipt['closed'] is True,'physical inventory drift')
    shared,total = receipt['shared'],receipt['reserved_extra']
    check(type(shared) is type(total) is int and plan['eye_bytes']<=shared<=plan['reserve']
          and plan['tail_bytes']+shared<=total<=plan['budget'],'unaccounted resident payload')
    check(type(receipt['fallbacks']) is int and not receipt['fallbacks']
          and digest(receipt['hits'])==digest(plan['expected']),'missed or changed cache path')
    if plan['mode']=='evo55':
        calibrate.verify_trace(plan,lines)
    else:
        check(not lines,'foreign Evo55 trace')
    return dict(tail_bytes=plan['tail_bytes'],reserved_extra=total,price_ns=None,deploy=False)
