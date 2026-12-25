# SPDX-License-Identifier: Apache-2.0
"""Additional coverage gate for ROOTS56 mode d + FFN57. Keep the original
identity/driver/controller/retirement checks and all raw lines separately."""
import json, math, re, sys
from pathlib import Path

MODES=('0','split','tail','split-live','tail-live')
TAGS={
    'K2RT_GROUP56': ('group','mode capture_pp capture_m1 gu kv meta declines grouped dense_submissions calls'),
    'K2RT_GROUP56_PROOF': ('group_proof','attempts misses groups borrowed root_x root_y'),
    'K2RT_FFN57': ('ffn57','mode attempts pattern unsafe candidates misses hits roots borrowed reuse submitted completed waits quant generic wave glu')
}
def need(ok,why):
    if not ok:raise ValueError(why)

def parse(lines):
    out={name:[] for name,_ in TAGS.values()}
    for line in lines:
        if 'K2RT_FFN57' not in line and 'K2RT_GROUP56' not in line:continue
        tag,*fields=line.split()
        need(tag in TAGS,'unexpected tag or bypass')
        name,keys=TAGS[tag]
        row={}
        for t in fields:
            m=re.fullmatch(r'([a-z0-9_]+)=(0|[1-9][0-9]{0,19})',t)
            need(m and m[1] not in row and int(m[2])<2**64,'invalid counter')
            row[m[1]]=int(m[2])
        need(set(row)==set(keys.split()) and not out[name],'missing/extra field or duplicated record')
        out[name].append(row)
    return out

def one(a,mode,*,scratch=True,model=True,fallback=False):
    n=MODES.index(mode)
    s=a['status']
    for tag,(name,fields) in TAGS.items():
        need(len(s[name])==int(name!='ffn57' or n>0),'missing or excess '+tag)
        for row in s[name]:
            need(set(row)==set(fields.split()) and all(type(i) is int and 0<=i<2**64 for i in row.values()),tag)
    r,=s['runtime']
    q,=s['share']
    ws,=s['common']
    p,=s['group_proof']
    g,=s['group']
    need(all(type(v) is int and 0<=v<2**64 for v in r.values()),'runtime fields')
    need(r['graphs'] and not s['queue'] and not s['evo'] and
         not any(r[k] for k in ('staged','readback','weight_uploads','close','bypass')), 'unexpected path')
    need((q['prepares'],q['reuse'],q['fallback'])==(r['prepare'],r['hits'],r['declines']), 'leases')
    hits=0
    if n:
        f,=s['ffn57']
        hits=f['hits']
        need(f['mode']==n and f['attempts']==f['pattern']+f['unsafe']+f['candidates'] and
             f['candidates']==hits+f['misses'],'attempt conservation')
        need(f['submitted']==f['completed']==5*hits and f['waits']==(3 if n%2 else 1)*hits
             and f['quant']==2*hits and f['generic']==f['wave']==f['glu']==hits,'partial queue')
        need(f['borrowed']==(3*hits if model else 0) and f['roots']<=(5*hits if scratch else 0)
             and (not scratch or f['roots']==5*hits) and f['reuse']<=(hits if n>2 else 0),'FFN view coverage')
        need((not fallback and hits>0) or (fallback and not f['attempts']),'zero-hit or ineligible')
    groups=g['capture_pp']+g['capture_m1']+g['gu']+g['kv']
    cols=groups+g['gu']+g['kv']
    need(g['mode']==2 and cols==g['grouped'] and p['groups']==groups and
         p['attempts']==groups+p['misses'] and p['misses']<=g['declines']<=p['attempts'] and
         g['kv']<=g['capture_m1'] and (not g['meta'] or g['gu']+g['kv']), 'group count')
    need(p['borrowed']==(cols if model else 0) and p['root_x']<=groups and p['root_y']<=cols,'tokens')
    need((p['root_x']>0 and p['root_y']>0) if scratch and not fallback else
         not (p['root_x'] or p['root_y']),'scratch counts')
    if fallback:
        need(not (p['attempts'] or hits or groups),'unsupported graph changed')
    else:
        need(g['capture_pp'] and g['capture_m1'] and g['gu']+hits and g['kv'] and not r['declines'],
             'insufficient projection coverage')
    leases=r['prepared_m1']+r['prepared_pp']
    need(g['dense_submissions']==r['ordinary_m1']+r['ordinary_pp']+cols+3*hits and
         q['prepared_matmuls']==leases+2*g['kv'] and
         r['workspace_calls']==ws['calls']==g['calls']==g['dense_submissions']+leases,'lost or duplicate work')
    need(a['mode'] in ('teacher','greedy') and a['cases'],'correctness arms')
    for c in a['cases']:
        need(c['n']>0 and c['steps']>=2 and math.isfinite(c['nll']) and c['nll']>=0 and
             all(re.fullmatch('[a-f0-9]{64}',c[k]) for k in ('words','top1')),'logit or id coverage')
    return dict(hits=hits,gu=g['gu'],calls=ws['calls'],waits=s['ffn57'][0]['waits'] if n else 0)

def review(record,lines,mode,scratch56,model56,*,mib,model=True,fallback=False):
    lines=list(lines)
    s=record['status']
    for key,val in parse(lines).items():
        need(key not in s or s[key]==val,'changed receipt')
        s[key]=val
    record['scratch']=scratch56.audit(lines,disabled=not mib)
    if mib:need(record['scratch']['capacity']==mib<<20,'pool capacity')
    record['ownership']=model56.check(lines,disabled=not model)
    return one(record,mode,scratch=bool(mib),model=model,fallback=fallback)

def verify(arms,*,reuse=True,**kw):
    modes=('0','split-live','tail-live') if reuse else ('0','split','tail')
    need(len(arms)==3,'expected control, split, tail')
    stats=[one(a,m,**kw) for a,m in zip(arms,modes)]
    def same(fn):
        x,y,z=map(fn,arms)
        need(x==y==z,'inputs, outputs, DSOs or coverage diverged')
    same(lambda a:(a['boot'],a['ctx'],a['ub'],a['mode'],a['cases'],
                   [a['meta'][k] for k in ('engine','model','ids','pins')]))
    def normalized(a):
        s=a['status']
        r,=s['runtime']
        g,=s['group']
        h=s['ffn57'][0]['hits'] if s['ffn57'] else 0
        return (g['gu']+h,r['ordinary_m1']+h,
                [r[k] for k in ('graphs','workspace_calls','ordinary_pp','prepared_pp','prepared_m1','declines')],
                [g[k] for k in ('kv','capture_pp','capture_m1','dense_submissions','meta')])
    same(normalized)
    b,c=(a['status'] for a in arms[1:])
    for k in ('group','group_proof','runtime'):
        need(b[k]==c[k],'split/tail mismatch '+k)
    def drop(d):return {k:v for k,v in d.items() if k not in ('waits','mode')}
    need(drop(b['ffn57'][0])==drop(c['ffn57'][0]),'different issued work')
    return {'arms':stats,'fewer_explicit_branch_waits':stats[1]['waits']-stats[2]['waits']}

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for k in ['strict','fallback','external','no-model']:p.add_argument('--'+k,action='store_true')
    p.add_argument('records',nargs=3,type=Path)
    o=p.parse_args()
    print(json.dumps(verify([json.loads(x.read_bytes()) for x in o.records],reuse=not o.strict,
        fallback=o.fallback,scratch=not o.external,model=not o.no_model)))
