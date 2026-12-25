# SPDX-License-Identifier: Apache-2.0
"""Read parent full graph records or validate the compact, sanitized fixtures."""
import json,hashlib,sys,runpy
from pathlib import Path
d=Path(__file__).resolve().parent
e=runpy.run_path(str(d/'evidence.py'))
need,digest,canonical=e['need'],e['digest'],e['canonical']

def graph(path,base):
    old=runpy.run_path(str(base/'graph/public/replay.py'))
    src=path.read_bytes()
    doc=json.loads(src)
    need(not doc['deploy'] and doc['variant']=='group','graph')
    arms=[doc['arms'][k] for k in ('0','capture','duo')]
    counts=old['verify'](arms)
    pack=[]
    for rec,item in zip(arms,counts):
        s=rec['status']
        pack.append(dict(receipt=rec['receipt'],launches=rec['launches'],counts=item,
            runtime=s['runtime'][0],group=s['group'],share=s['share'][0]))
    return dict(source=digest(src),cases=digest(canonical(arms[0]['cases'])),
        steps=[[c['n'],c['steps']] for c in arms[0]['cases']],arms=pack)

def checkgraph(j,layers=42):
    a,b,c=j['arms']
    g,=c['group']
    r=c['runtime']
    prompts=len(j['steps'])
    dec=sum(steps-1 for _,steps in j['steps'])
    total=prompts+dec
    need(a['launches']==b['launches']==c['launches']+g['gu']+g['kv'],'physical reduction')
    need(all(x['counts']['projections']==7*layers*total==x['runtime']['workspace_calls'] and
             not x['counts']['declines'] for x in j['arms']),'total')
    need(g['gu']==layers*dec+prompts and g['kv']==layers*dec==g['capture_m1'] and
         g['capture_pp']==prompts*(2*layers-1),'expected graph count')
    need(not r['prepared_m1'] and r['prepared_pp']==prompts*(3*layers-1) and
         r['prepared_pp']+g['dense_submissions']==r['workspace_calls'] and
         r['prepared_pp']+2*g['kv']==c['share']['prepared_matmuls'],'remainder')
    print('GROUP56 Mini PP estimated from aggregate: KV',prompts*layers*2,'FFN',prompts*(layers-1),
          'actual prepared_pp',r['prepared_pp'],'paired GU',g['gu'],'KV',g['kv'])

def checkcomponents(pack):
    seen=set();pairs={}
    for r in pack['rows']:
        v,k,t=r['variant'],r['kind'],r['tag']
        need((v,k,t) not in seen and t in ('m','t'),'duplicate')
        seen.add((v,k,t))
        need(r['launches']==e['LAUNCH'][k][e['VARIANTS'].index(v)],'launches')
        need(r['words']==(2560 if k=='qkv' else 2048+3*(6144 if t=='m' else 5632)),'full words')
        signature=(r['parent'],r['input_digest'],r['word_digest'])
        need(signature==pairs.setdefault((k,t),signature),'parent or outputs')
        ff=k=='ffn'
        s=r['schedule']
        if v=='duo':
            need(s==dict(slot57=[3,2,2] if ff else [3,1,1],slot59=[2,2,1] if ff else [3,3,2],
                         projection_waits=[3,3,2],duo=[0,0,1]),'duo')
        else:
            q,g,w=(2,2,1) if ff else (1,3,0)
            g-=int(v[-1]);n=q+g+2*w
            need(s['reports']==[[0]*8,[2,n,n,g+2*w,q,g,w,w],[3,n,n,1,q,g,w,w]],'queue')
    need(len(seen)==12 and sum(x['launches'] for x in pack['rows'])==pack['check_launches']==204
         and sum(2*x['words'] for x in pack['rows'])==pack['comparisons']==267264,'coverage')
    print('GROUP/QUEUE56 12 components 204 physical launches 267264 compared words')
if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='extract':
        p=Path(sys.argv[2])
        got=graph(p/'front56groupm.json',Path(sys.argv[3]))
        checkgraph(got)
        with (d/'mini56.json').open('x',encoding='ascii',newline='\n') as f:json.dump(got,f,sort_keys=True,indent=2)
    a,b=[json.loads((d/f).read_bytes()) for f in ['check56.json','mini56.json']]
    checkcomponents(a);checkgraph(b)
    if len(sys.argv)==3:
        p=Path(sys.argv[1])
        need(a==e['collect'](p),'component records')
        need(b==graph(p/'front56groupm.json',Path(sys.argv[2])),'graph records')
        print('raw parent receipts rechecked')
    schedules=e['pairs']([[k,100 if k=='B' else 80] for k in e['ORDER']])
    need([x['order'] for x in schedules]==['ABBA','BAAB','BCCB','CBBC','ACCA','CAAC'] and
         [s['delta_pct'] for s in schedules[2:4]]==[-20,-20],'synthetic timing self-test')
