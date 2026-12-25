# SPDX-License-Identifier: Apache-2.0
"""Replay e2e56.one receipts. No model or device access. This is an additional
coverage and output check; identity, card health and raw logs stay with the owner.
"""
import json, math, re, sys
from pathlib import Path

def need(ok, what):
    if not ok: raise ValueError(what)

def one(a, mode):
    s=a['status']
    r,=s['runtime']
    ws,=s['common']
    q,=s['share']
    need(not s['evo'] and not s['queue'],'isolate graph change')
    need(all(type(v) is int and v>=0 for v in r.values()),'runtime fields')
    need(all(r[k]==0 for k in ['staged','readback','weight_uploads','close','bypass']),'handoff')
    need(q['fallback']==r['declines'] and q['prepares']==r['prepare'] and q['reuse']==r['hits'],'activation')
    need(r['graphs']>0 and r['workspace_calls']==ws['calls'],'graph')
    g=s.get('group',[])
    cap=gu=kv=0
    if mode:
        x,=g
        need(all(type(v) is int and v>=0 for v in x.values()),'group fields')
        need(x['mode']==mode and x['calls']==r['workspace_calls'],'mode')
        cap=x['capture_pp']+x['capture_m1']
        gu,kv=x['gu'],x['kv']
        need(mode==2 or not (gu or kv or x['meta']),'capture only')
        need(x['grouped']==cap+2*(gu+kv),'group count')
        need(x['dense_submissions']==r['ordinary_m1']+r['ordinary_pp']+x['grouped'],'dense count')
        need(kv<=x['capture_m1'],'KV needs snapshot')
    else:
        need(not g,'unexpected enabled path')
    leases=r['prepared_pp']+r['prepared_m1']
    need(q['prepared_matmuls']==leases+2*kv,'shared count')
    need(r['ordinary_pp']+r['ordinary_m1']+leases+cap+2*(gu+kv)==ws['calls'],'logical projections')
    need(a['mode'] in ('teacher','greedy') and a['cases'],'correctness only')
    for c in a['cases']:
        need(math.isfinite(c['nll']) and c['nll']>=0 and c['steps']>=2 and c['n']>0,'case')
        need(all(re.fullmatch('[0-9a-f]{64}',c[k]) for k in ['words','top1']),'full logits and ids')
    return dict(projections=ws['calls'],capture=cap,gu=gu,kv=kv,declines=r['declines'])

def key(a):
    m=a['meta']
    return (a['boot'],m['engine'],m['model'],m['ids'],a['ctx'],a['ub'],a['mode'],a['cases'])

def verify(arms, fallback=False):
    a,b,c=arms
    need(key(a)==key(b)==key(c),'inputs, outputs or boot diverged')
    need(a['meta']['pins']==b['meta']['pins']==c['meta']['pins'],'mixed DSO stacks')
    checks=[one(x,i) for i,x in enumerate(arms)]
    need(len({x['projections'] for x in checks})==1,'projection loss')
    if fallback:
        need(checks[0]==checks[1]==checks[2] and
             a['status']['runtime']==b['status']['runtime']==c['status']['runtime'],'unsupported shape changed')
    else:
        need(checks[1]['capture'] and checks[2]['gu'] and checks[2]['kv'],'insufficient M1 coverage')
        need(all(x['declines']==0 for x in checks),'unexpected fallbacks')
    return checks

if __name__=='__main__':
    op,*files=sys.argv[1:]
    read=lambda p:json.loads(Path(p).read_bytes())
    if op=='baseline':
        need(files,'missing input')
        for p in files:
            d=read(p)
            a=d['arms']['b']
            need(d['exact'] is True and key(a)==key(d['arms']['o']),'original agreement')
            print(json.dumps(one(a,0),sort_keys=True))
    else:
        need(op in ('compare','fallback'),'baseline PACK... | compare|fallback OFF CAPTURE DUO')
        print(json.dumps(verify(list(map(read,files)),op=='fallback'),sort_keys=True))
