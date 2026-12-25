# SPDX-License-Identifier: Apache-2.0
"""Check raw three-arm JSON or parent-wrapped check against reference hashes."""
import sys, json, re
from pathlib import Path
def need(flag,key):
    if not flag:raise ValueError(key)
def verify(x):
    ff='ff' in x
    need(ff!=('kv' in x) and type(x['m']) is int and x['m']==1 and type(x['check']) is bool,'mode')
    need((x['ff'] in (5632,6144) and x['xdnn_glu'] is True) if ff else x['kv']==256,'shape')
    need(x['same_words_per_comparison']==(3*x['ff']+2048 if ff else 2560),'words')
    need(x['arms']==['original','segmented','tail'],'arms')
    p=x['pair']
    need(type(p) is int and p in (0,1),'pair')
    order='ABC' if x['check'] else 'ABCABBABAABBCCBCBBCACCACAAC'
    events=x['events']
    need(len(x['reports'])==x['runs']==len(events)==len(order),'runs')
    for i,(arm,(tag,ns),r) in enumerate(zip(order,events,x['reports']),1):
        need(tag==arm and type(ns) is int and ns>0,'event')
        generic=(2 if ff else 3)-p
        q,down=(2,1) if ff else (1,0)
        n=q+generic+2*down
        expected=[0]*8 if arm=='A' else [i,n,n,generic+2*down if arm=='B' else 1,q,generic,down,down]
        need(all(type(v) is int for v in r) and r==expected,'report '+str(i))
    # Only B:C isolates the wait schedule. Preserve both orderings.
    pairs=[]
    for i in (11,15) if not x['check'] else ():
        values=events[i:i+4]
        tag=''.join(z[0] for z in values)
        need(tag in ('BCCB','CBBC'),'direction')
        b,c=[sum(v for t,v in values if t==k) for k in 'BC']
        pairs.append(dict(order=tag,segmented_ns=b,tail_ns=c,delta_pct=100*(c-b)/b))
    return dict(kind='ffn' if ff else 'qkv',width=x.get('ff',256),pair=p,check=x['check'],
                logical_words=x['same_words_per_comparison'],timing=pairs)
def compare(new,base):
    z=verify(new['output'])
    need(z['check'] and base['output']['check'] is True,'check required')
    for key in ('kind','m','width','model','inputs','w','x'):
        need(new['contract'][key]==base['contract'][key],'input '+key)
    need(new['contract']['kind']==z['kind'] and new['contract']['width']==z['width'] and
         new['contract']['m']==1,'metadata')
    need(set(new['words'])==({'gate','up','h','y'} if z['kind']=='ffn' else {'q','k','v'}),'keys')
    need(new['words']==base['words'] and all(re.fullmatch('[0-9a-f]{64}',v) for v in new['words'].values()),'A parent')
    return z
if __name__=='__main__':
    if len(sys.argv) not in (2,3):raise ValueError('replay.py OUT.json [PARENT.json]')
    a,*b=[json.loads(Path(p).read_bytes()) for p in sys.argv[1:]]
    print(json.dumps(compare(a,b[0]) if b else verify(a.get('output',a)),sort_keys=True))
