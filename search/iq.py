# SPDX-License-Identifier: Apache-2.0
"""Observed IQ component proposals, guarded footprints and paired feedback.

The parent authenticates the catalog, the immutable compiler identity and
the original protocol result. No deployment or whole-callback pricing.
"""
from statistics import median
from compiler.ir import regions as ir
from compiler.kl1_iq import Region, Study, Comparison, DIMS, FORMATS
from compiler.kl1_top8 import ORDER
from compiler.portfolio import check, digest, pin
from . import cost, timing

# Existing kl1_top8 review / prioritize signatures use these module attributes.
cost53 = cost
timing51 = native = timing


def footprints(p,kind):
    """Whole guarded buffers, including both saved reference tensors for component gates."""
    m=p.rows
    def side(role,fmt):
        k,n=DIMS[role]
        return [m*256,m*k*n//4,m*k*32,k*n//256*FORMATS[fmt][2],
                8256 if fmt=='IQ2_S' else 1216,m*256,k*n]
    if kind=='chain':
        raw=[64,*side('down',p.formats[1]),m*8192,*side('gu',p.formats[0]),32768,16384,m*8192]
        images=[3072,5760,2560,3328 if m==4 else 4096]
    else:
        k,n=DIMS[p.role]
        raw=[*side(p.role,p.formats[0]),m*k*4,m*n*4,m*k*n//4,m*n*4]
        images=[5760,2560,4096,3328 if kind=='pair' else 7424]
    for f in set(p.formats):
        images.extend([3648,7552] if f=='IQ2_S' else [3264,7744])
    return [v+512 for v in raw],sorted(images)


def extract(records, *, source):
    """Read observed parent-child edges only. No Cartesian product of widths, experts or layers."""
    check(pin(source), 'catalog source')
    table = {}
    regions = set()
    for r in records:
        p=Region(**{k:tuple(v) if type(v) is list else v for k,v in r['region'].items()})
        check(type(r['unique']) is int and type(r['pd']) is int and r['unique']==p.rows and r['pd']==0 and pin(r['backend']) and
              all(pin(v) for v in r['packages']) and len(set(r['packages']))==len(r['packages'])==
              (1 if r['kind']=='fold2' else 2),'scope')
        sizes=r['banks']
        check(type(sizes) is list and len(sizes)==(19 if r['kind']=='chain' else 11) and
              all(type(n) is int and n>512 for n in sizes),'bank sizes')
        for size in sizes:ir.Access('GM',256,size-512,size).validate(ir.DEVICE)
        roles=('gu','down') if p.role=='expert' else (p.role,)
        for role in roles:
            k,n=DIMS[role]
            check(p.rows*k*n//4+512 in sizes and k*n+512 in sizes,'missing P/W')
        code=r['images']
        check(digest((sizes,sorted(code)))==digest(footprints(p,r['kind'])),'region coverage')
        check(len(code)==(8 if len(set(p.formats))>1 else 6) and
            all(type(n) is int and 0<n<=ir.DEVICE.image_bytes and n%64==0 for n in code),'code')
        minimum=sum((n+4095)//4096*4096 for n in sizes)+len(code)*ir.DEVICE.image_bytes
        key=digest((source,ir.REGIONS['moe'],r))
        s=Study(p,r['kind'],r['backend'],key,minimum,tuple(r['recipes']),tuple(map(tuple,r['geometry'])))
        check(s.key not in table and (p,s.kind) not in regions,'duplicate anchor')
        regions.add((p,s.kind))
        table[s.key]=s
    check(table,'empty catalog')
    return table


def ranking(table,observations):
    nodes=[n for s in table.values() for n in s.nodes()]
    wanted={s.nodes()[1]['key']:s.nodes()[1] for s in table.values()}
    seen, windows, history = set(), set(), []
    for audit in observations:
        label=audit['label']
        k=label['key']
        check(k in wanted and k not in seen and all(label[a]==b for a,b in wanted[k].items())
              and audit['sample_digest']==digest(audit['events']) and audit['closed'] is True,'feedback')
        seen.add(k)
        check(len(audit['windows'])==2 and len(set(audit['windows']))==2 and all(map(pin,audit['windows']))
              and windows.isdisjoint(audit['windows']),'shared windows')
        windows.update(audit['windows'])
        s=table[audit['study']]
        check(s.kind!='fold2' and s.nodes()[1]['key']==k and
              label==effect(s,audit['events'])['label'],'recompute')
        history.append(label)
    return [k for k in cost.rank(nodes,history) if k in wanted and k not in seen]


def effect(s,events):
    check(s.kind in ('pair','chain') and len(events)==10 and all(
        type(t) is int and t>0 and arm==key for (arm,t),key in zip(events,ORDER)),'order')
    timed=events[2:]
    effects=timing.blocks(timed)
    timing.original_effects(timed,dict(zip(('ABBA','BAAB'),effects)))
    diff=[(t-u)*(1 if arm=='A' else -1) for (arm,t),(_,u) in zip(timed[::2],timed[1::2])]
    a,b=[median(t for side,t in timed if arm==side) for arm in 'AB']
    win=min(diff)>0 and min(effects)>0
    return dict(label=dict(s.nodes()[1],status='measured',gain=100*(1-b/a),
                     verdict='graph-review' if win else 'no-win'),
                effects=effects,deltas=diff,median_ns=[a,b],events=events,sample_digest=digest(events))


def feedback(s,checked,cohort=None):
    """checked is produced by the original protocol gate. Never infer issued or setup from phase times."""
    check(checked['study']==s.key and checked['source']=='hardware' and checked['verified'] is True
        and checked['closed'] is True and checked['output']==s.region.oracle and checked['differences']==0
        and type(checked['differences']) is int and type(checked['pd']) is int
        and checked['profile'] is False and checked['pd']==0 and pin(checked['gate']),'review')
    if checked['mode']=='precision':
        check('events' not in checked,'diagnostic timing')
        return None,None
    check(checked['mode']=='paired' and s.kind!='fold2' and type(checked['verified_calls']) is int
          and checked['verified_calls']==10,'unpaired family')
    windows=tuple(checked['windows'])
    check(len(set(windows))==len(windows)==2 and all(map(pin,windows)),'windows')
    events=tuple(map(tuple,checked['events']))
    result=dict(effect(s,events),study=s.key,windows=windows,closed=True)
    if cohort is None:return result,None
    check(cohort['hardware_verified'] is True and cohort['resident'] is True and
          tuple(cohort['windows'])==windows and cohort['backend']==s.artifact and
          type(cohort['pd']) is int and cohort['pd']==0 and pin(cohort['hardware']) and cohort['authenticated']==digest(checked)
          and cohort['inventory']==s.structure,'unverified hardware or setup')
    c=Comparison(s,cohort['hardware'],0,windows,digest((checked,cohort)),10,cohort['reserved'],0,
                 s.region.oracle,events,True,True)
    c.offers()
    return result,c
