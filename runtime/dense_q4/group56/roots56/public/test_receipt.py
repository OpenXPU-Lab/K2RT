# SPDX-License-Identifier: Apache-2.0
"""Counter unit tests. Synthetic projections are never saved as receipts."""
import copy, json, runpy, sys
from pathlib import Path
base=Path(__file__).resolve().parent
p=runpy.run_path(str(base/'roots56.py'))
legacy=runpy.run_path(str(base/'../../graph/public/replay.py'))
negative=0
def deny(fn,*args,**kw):
    global negative
    try: fn(*args,**kw)
    except ValueError: negative+=1
    else: raise AssertionError(args)
def line(tag,obj):
    return tag+' '+' '.join('%s=%s'%x for x in obj.items())
empty=p['parse']([])
for file in sys.argv[1:]:
    doc=json.loads(Path(file).read_bytes())
    a=doc['arms']['b']
    assert doc['exact'] and legacy['key'](a)==legacy['key'](doc['arms']['o'])
    a['status'].update(empty)
    assert not p['check'](a['status'],0)['hit']
    print('unmodified baseline',Path(file).name,legacy['one'](a,0))
    fallback=bool(a['status']['runtime'][0]['declines'])
    modes=[a]
    for mode in (1,2):
        b=copy.deepcopy(a)
        s=b['status'];r,=s['runtime'];q,=s['share']
        pp=one=int(not fallback)
        duo=int(not fallback and mode==2)
        pcount=pp+one+4*duo
        r['prepared_pp']-=pp
        r['prepared_m1']-=one+4*duo
        q['prepared_matmuls']-=pp+one+2*duo
        g=dict(mode=mode,capture_pp=pp,capture_m1=one,gu=duo,kv=duo,meta=duo,declines=0,
               grouped=pcount,dense_submissions=pcount+r['ordinary_m1']+r['ordinary_pp'],calls=r['workspace_calls'])
        groups=pp+one+2*duo
        proof=dict(groups=groups,attempts=groups,misses=0,borrowed=pcount,root_x=groups,root_y=pcount)
        lines=[line('K2RT_GROUP56',g),line('K2RT_GROUP56_PROOF',proof)]
        s.update(p['parse'](lines))
        check=lambda status:p['check'](status,mode,scratch=True,model=True,fallback=fallback)
        assert check(s)['hit']==(not fallback)
        modes.append(b)
        for tag in ('group','group_proof'):
            for k in s[tag][0]:
                if k in ('meta','declines'):continue
                bad=copy.deepcopy(s);bad[tag][0][k]+=1
                deny(check,bad)
        for bad in [lines[:1],lines[1:],lines+lines,['K2RT_GROUP56_BYPASS reason=policy'],
                    [lines[0]+' mode=1',lines[1]],[lines[0],lines[1]+' detail=-1']]:
            deny(lambda:check(dict(s,**p['parse'](bad))))
        if not fallback:
            for k in ['root_x','root_y','borrowed']:
                bad=copy.deepcopy(s);bad['group_proof'][0][k]=0;deny(check,bad)
    legacy['verify'](modes,fallback)
print('synthetic mixed receipts and fallback, negatives',negative)
if not negative: raise ValueError('supply original teacher receipts')
