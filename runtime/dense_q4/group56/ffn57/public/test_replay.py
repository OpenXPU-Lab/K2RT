# SPDX-License-Identifier: Apache-2.0
"""Synthetic counters, optionally over actual parent-case envelopes. No saved receipts."""
import copy, json, runpy, sys
from pathlib import Path
m=runpy.run_path(str(Path(__file__).with_name('replay.py')))
verify,parse=m['verify'],m['parse']
denied=0
def reject(fn,*args,**kw):
    global denied
    try:fn(*args,**kw)
    except ValueError:denied+=1
    else:raise AssertionError('invalid receipt accepted')
def line(tag,d):return tag+' '+' '.join('%s=%d'%x for x in d.items())
def trial(rec,fallback=False):
    for live in (False,True):
        arms=[]
        for mode in ((0,3,4) if live else (0,1,2)):
            a=copy.deepcopy(rec);arms.append(a)
            s=a['status'];r,=s['runtime'];q,=s['share']
            use=int(not fallback);h=use*int(bool(mode))
            # Switch one PP and one M1 capture, two GU and one KV pair.
            r['prepared_pp']-=use;r['prepared_m1']-=7*use
            q['prepared_matmuls']-=6*use
            r['ordinary_m1']-=h
            gu=2*use-h;cols=8*use-2*h;groups=5*use-h
            g=dict(mode=2,capture_pp=use,capture_m1=use,gu=gu,kv=use,meta=0,declines=0,
                   grouped=cols,dense_submissions=cols+3*h+r['ordinary_pp']+r['ordinary_m1'],
                   calls=r['workspace_calls'])
            p=dict(attempts=groups,misses=0,groups=groups,root_x=groups,root_y=cols,borrowed=cols)
            lines=[line('K2RT_GROUP56',g),line('K2RT_GROUP56_PROOF',p)]
            if mode:
                f=dict(mode=mode,attempts=2*h,pattern=0,unsafe=0,candidates=2*h,misses=h,hits=h,
                       roots=5*h,borrowed=3*h,reuse=live*h,submitted=5*h,completed=5*h,
                       waits=(3 if mode%2 else 1)*h,quant=2*h,generic=h,wave=h,glu=h)
                lines.append(line('K2RT_FFN57',f))
                for bad in [lines+lines[-1:],lines+['K2RT_GROUP56_BYPASS'],[lines[-1]+' mode=4'],
                            [lines[-1].replace('hits=','hits=-')],[lines[-1]+' words=1']]:
                    reject(parse,bad)
            s.update(parse(lines))
        v=verify(arms,reuse=live,fallback=fallback)
        assert v['fewer_explicit_branch_waits']==2*use
        reject(verify,arms,reuse=live,fallback=not fallback)
        for key in ('ffn57','group','group_proof','runtime'):
            for field in arms[-1]['status'][key][0]:
                bad=copy.deepcopy(arms);bad[-1]['status'][key][0][field]+=1
                reject(verify,bad,reuse=live,fallback=fallback)
        for field in ('words','top1'):
            bad=copy.deepcopy(arms);bad[1]['cases'][0][field]='a'*64
            reject(verify,bad,reuse=live,fallback=fallback)
        reject(verify,arms[::-1],reuse=live,fallback=fallback)
        bad=copy.deepcopy(arms)
        bad[2]['status']['ffn57']=[]
        reject(verify,bad,reuse=live,fallback=fallback)
def sample():
    return dict(mode='teacher',meta=dict(engine='a',pins={},ids='b',model='c'),ub=512,ctx=1024,boot='test',
        cases=[dict(n=128,steps=3,nll=1,words='1'*64,top1='2'*64)],
        status=dict(queue=[],evo=[],common=[dict(calls=17)],
            runtime=[dict(ordinary_m1=4,ordinary_pp=2,prepared_m1=9,prepared_pp=2,workspace_calls=17,
                          graphs=4,prepare=4,hits=5,declines=0,bypass=0,close=0,weight_uploads=0,staged=0,readback=0)],
            share=[dict(prepared_matmuls=11,prepares=4,reuse=5,fallback=0)]))
trial(sample());trial(sample(),True)
for fname in sys.argv[1:]:
    j=json.loads(Path(fname).read_bytes())
    assert j['exact'] is True and j['arms']['o']['cases']==j['arms']['b']['cases']
    a=j['arms']['b']
    trial(a,bool(a['status']['runtime'][0]['declines']))
print('FFN57 synthetic receipt tests, optional parent envelopes',len(sys.argv)-1,'negative cases',denied)
