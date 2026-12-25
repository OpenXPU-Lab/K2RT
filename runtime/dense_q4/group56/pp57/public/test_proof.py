# SPDX-License-Identifier: Apache-2.0
"""Counters are perturbed only in memory. No simulated receipt is written."""
import json, sys, runpy, hashlib, copy
from pathlib import Path
from types import SimpleNamespace

here=Path(__file__).resolve().parent
def module(path):return SimpleNamespace(**runpy.run_path(str(path)))
p=module(here/'proof.py')
base=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else here.parents[1]
f=module(Path(sys.argv[3]) if len(sys.argv)>3 else base/'ffn57/public/replay.py')
def den(fn):
    try:fn()
    except ValueError:return 1
    raise RuntimeError('accepted corrupted record')
def check(ok):
    if not ok:raise ValueError('fixture mismatch')
def proof(parent,layers):
    a=copy.deepcopy(parent)
    s=a['status']
    check('pp57' not in s and 'ffn57' not in s)
    s.update(pp57=[],ffn57=[])
    b=copy.deepcopy(a)
    s=b['status']
    g,=s['group']
    r,=s['runtime']
    h=r['prepared_pp']
    prompts=len(a['cases'])
    kv=2*layers*prompts
    check(h==kv+(layers-1)*prompts)
    r['prepared_pp']=0
    g['dense_submissions']+=h
    v=dict(attempts=h,misses=0,hits=h,kv=kv,ff=h-kv,root_x=h,root_y=h,borrowed=h,waits=h)
    s['pp57']=[v]
    line='K2RT_PP57 '+' '.join(k+'='+str(z) for k,z in v.items())
    check(p.parse([line])==[v])
    check(p.verify(a,b,f)['on']['pp']==h)
    n=0
    for bad in [[line,line],[line+' hits=1'],[line+' other=2'],[line.split(' waits')[0]],[line.replace('misses=0','misses=-1')]]:
        n+=den(lambda:p.parse(bad))
    for d,keys in ((v,v.keys()),(r,['ordinary_m1','prepared_m1','prepared_pp','graphs']),
                   (g,['dense_submissions','capture_pp']), (b,['launches'])):
        for k in keys:
            d[k]+=1
            n+=den(lambda:p.verify(a,b,f))
            d[k]-=1
    v['ff']+=1;v['kv']-=1
    n+=den(lambda:p.verify(a,b,f))
    v['ff']-=1;v['kv']+=1
    s['pp57']=[]
    n+=den(lambda:p.verify(a,b,f))
    print('synthetic changes only',layers,'layers',h,'projections, rejects',n)

if __name__=='__main__':
    if len(sys.argv)<2:
        print('usage: test_proof.py incoming [group56 [ffn57_replay.py]]')
        raise SystemExit(2)
    graph=module(base/'graph/public/replay.py')
    roots=module(base/'roots56/public/roots56.py')
    for tag,layers in [('m',42),('t',22)]:
        raw=(Path(sys.argv[1])/('joint56'+tag+'.json')).read_bytes()
        arms=json.loads(raw)['arms']
        a=arms['duo']
        graph.verify([arms[k] for k in ['0','capture','duo']])
        roots.check(a['status'],2,scratch=True,model=True)
        print('verified parent',tag,hashlib.sha256(raw).hexdigest(),a['launches'])
        proof(a,layers)
