# SPDX-License-Identifier: Apache-2.0
"""Explicit synthetic schema and rejection tests, no timing data or device."""
import runpy
from pathlib import Path
from copy import deepcopy
d=Path(__file__).resolve().parent
validate=runpy.run_path(str(d.parent.parent/'duo/public/results.py'))['validate']
verify=runpy.run_path(str(d/'replay.py'))['verify']
def must_fail(fn,*args):
    try:fn(*args)
    except ValueError:return
    raise AssertionError('negative accepted')
for ff in (0,5632,6144):
    for check in (True,False):
        e=[[c,i+1] for i,c in enumerate('ABC' if check else 'ABCABBABAABBCCBCBBCACCACAAC')]
        x=dict(m=1,check=check,arms=['original','capture','duo'],runs=len(e),events=e,
               same_words_per_comparison=ff*3+2048 if ff else 2560,
               slot57=[3,2,2] if ff else [3,1,1],slot59=[2,2,1] if ff else [3,3,2],
               projection_waits=[3,3,2],duo=[0,0,1])
        x.update({'ff':ff} if ff else {'kv':256})
        assert len(validate(x)['pairs'])==(0 if check else 6)
        must_fail(validate,dict(x,runs=1))
        must_fail(validate,dict(x,slot57=[1,1,1]))
        e[1][1]=False
        must_fail(validate,x)
def record(m,zero=False):
    gu=kv=int(m==2 and not zero)
    cap=int(m>0 and not zero)*(2-gu)
    g=cap+2*(gu+kv)
    lease=5-g
    common=dict(calls=7)
    r=dict(graphs=1,close=0,prepared_m1=lease,prepared_pp=0,ordinary_pp=1,ordinary_m1=1,
        hits=0,prepare=0,declines=0,bypass=0,weight_uploads=0,staged=0,readback=0,workspace_calls=7)
    share=dict(prepared_matmuls=lease+2*kv,prepares=0,reuse=0,fallback=0)
    group=dict(gu=gu,kv=kv,mode=m,capture_m1=cap,capture_pp=0,grouped=g,meta=0,calls=7,dense_submissions=g+2)
    return dict(status=dict(runtime=[r],common=[common],share=[share],queue=[],evo=0,group=[group] if m else []),
        meta=dict(model=1,ids=1,pins={},engine=1),boot=1,ctx=1,ub=1,mode='teacher',
        cases=[dict(nll=0,steps=2,n=1,words='f'*64,top1='a'*64)])
for fallback in (False,True):
    arms=[record(i,fallback) for i in range(3)]
    verify(arms,fallback)
    changed=deepcopy(arms)
    changed[2]['cases'][0]['words']='b'*64
    must_fail(verify,changed,fallback)
    arms[2]['status']['group'][0]['gu']+=1
    must_fail(verify,arms,fallback)
print('synthetic schemas positive=8 negative=22')
