# SPDX-License-Identifier: Apache-2.0
"""Additive proof checks, independent of the owner health and identity gates."""
import re

GROUP = 'mode capture_pp capture_m1 gu kv meta declines grouped dense_submissions calls'.split()
PROOF = 'attempts misses groups borrowed root_x root_y'.split()

def need(ok, why):
    if not ok:
        raise ValueError(why)

def parse(lines):
    out = {'group': [], 'group_proof': []}
    for line in lines:
        if 'K2RT_GROUP56' not in line:
            continue
        prefix, *fields = line.split()
        if prefix == 'K2RT_GROUP56':
            name, expected = 'group', GROUP
        elif prefix == 'K2RT_GROUP56_PROOF':
            name, expected = 'group_proof', PROOF
        else:
            raise ValueError('group bypass or malformed tag')
        row = {}
        for field in fields:
            match = re.fullmatch(r'([a-z_0-9]+)=(0|[1-9][0-9]*)',field)
            need(match and match[1] not in row and len(match[2])<=20, 'invalid or duplicate field')
            row[match[1]] = int(match[2])
        need(set(row)==set(expected) and max(row.values()) < 2**64,'unexpected fields')
        out[name].append(row)
    return out

def check(status, mode, *, scratch=False, model=False, fallback=False):
    """Call AFTER group56.one + scratch56.audit + model56.check.
    Requires nonzero PP/M1 coverage for mixed workloads and both DUO kinds
    in mode 2. Mode denotes the requested route, not a result.
    """
    need(type(mode) is int and mode in (0,1,2),'unknown mode')
    for name,keys in [('group',GROUP),('group_proof',PROOF)]:
        rows=status[name]
        need(len(rows)==int(mode!=0),'missing or duplicate receipt')
        for r in rows:
            need(set(r)==set(keys) and all(type(v) is int and 0<=v<2**64 for v in r.values()),
                 'corrupt proof')
    if not mode:
        return {'hit':False,'projections':0}
    g,=status['group']
    p,=status['group_proof']
    r,=status['runtime']
    q,=status['share']
    ws,=status['common']
    cap=g['capture_pp']+g['capture_m1']
    pair=g['gu']+g['kv']
    groups=cap+pair
    projections=groups+pair
    need(g['mode']==mode and g['grouped']==projections and p['groups']==groups, 'group accounting')
    need(p['attempts']==groups+p['misses'] and p['misses']<=g['declines']<=p['attempts'],
         'misses counted as hits')
    need(mode==2 or not (pair or g['meta']), 'unexpected joint submit')
    need(not g['meta'] or pair,'skipped metadata without pair')
    need(g['kv']<=g['capture_m1'],'KV requires M1 lease')
    need(g['dense_submissions']==r['ordinary_m1']+r['ordinary_pp']+projections,
         'dense accounting')
    prepared=r['prepared_m1']+r['prepared_pp']
    need(q['prepared_matmuls']==prepared+2*g['kv'] and
         ws['calls']==r['workspace_calls']==g['calls']==prepared+g['dense_submissions'],
         'lost or duplicate workspace calls')
    need(not any(r[k] for k in ('bypass','staged','readback','weight_uploads','close')), 'host boundary')
    need(p['root_x']<=groups and p['root_y']<=projections and p['borrowed']<=projections,'view counts')
    if fallback:
        need(not (p['attempts'] or projections),'unexpected eligible route')
    else:
        need(g['capture_pp'] and g['capture_m1'] and (mode!=2 or (g['gu'] and g['kv'])),
             'insufficient actual coverage')
    need(p['borrowed']==(projections if model else 0),'model token coverage')
    if scratch and not fallback:
        need(p['root_x'] and p['root_y'],'no checked scratch endpoints')
    else:
        need(not p['root_x'] and not p['root_y'],'unexpected scratch')
    return {'hit':bool(groups),'projections':projections,'groups':groups,
            'borrowed':p['borrowed'],'root_x':p['root_x'],'root_y':p['root_y']}

def review(record, lines, mode, group56, scratch56, model56, *, mib=0, model=False, fallback=False):
    """Combine existing controller review modules without patching any of them."""
    lines=list(lines)
    status=record['status']
    for k,v in parse(lines).items():
        need(k not in status or status[k]==v, 'mismatched earlier receipt')
        status[k]=v
    record['group_result']=group56.one(record, mode)
    record['scratch']=scratch56.audit(lines,disabled=not mib)
    if mib:
        need(record['scratch']['capacity']==mib<<20,'arena size')
    record['ownership']=model56.check(lines,disabled=not model)
    record['proof']=check(status,mode,scratch=bool(mib),model=model,fallback=fallback)
    return record['proof']
