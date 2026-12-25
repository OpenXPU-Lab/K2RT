# SPDX-License-Identifier: Apache-2.0
"""Synthetic acceptance and rejection paths, optionally grounded in local controls."""
from pathlib import Path
import runpy,copy,sys,json
g=runpy.run_path(str(Path(__file__).with_name("gate.py")))
def deny(f):
    try:f()
    except ValueError:return
    raise AssertionError("accepted bad counts")
for tag,n in [('m',42),('t',22),('l',32)]:
    sessions=g['basic'](n)
    lines=[]
    for v in sessions:
        c=len(v)*n
        lines.append(f'K2RT_KV57 pd=0 calls={c} rows={sum(v)*n} half={c} m1={v.count(1)*n} scan={c} reduce={c}')
    bad=0
    if len(sys.argv)>1:
        parent=Path(sys.argv[1])
        def read(arm):
            return json.loads((parent/('n55kv56'+tag+arm+'basic.json')).read_bytes())
        original,cpu,bridge=map(read,['orig','cpu','bridge'])
        g['need'](original['pairs']==bridge['pairs'] and not bridge['strict'] and cpu['strict'],'control')
        for v in bridge['pairs']:bad+=v['changed_f32_words']
        g['need'](bad>0,'expected rollback fault')
        deny(lambda:g['gate'](bridge,lines,n))
        # Exercise the passing validator with synthesized body, never export.
        a=copy.deepcopy(bridge)
        a.update(strict=True,pairs=cpu['pairs'])
    else:
        a=dict(meta={'suite':'basic'},rows=48 if n==32 else 68,strict=True,
               runtime=[dict(staged=0,readback=0,weight_uploads=0,close=0,bypass=0)],pairs=[])
        for i,name in enumerate(g['PAIRS']):
            count=(5 if n==32 else 7)-int(i in (1,2))
            a['pairs'].append(dict(case=name,compared_rows=count,top1_matches=count,
                                  bitwise=True,changed_f32_words=0,max_abs=0))
    result=g['gate'](a,lines,n)
    for changed in ([],lines[:3],lines+lines[:1],[lines[0].replace('pd=0','pd=1')]+lines[1:],
                    [lines[0]+' scan=1']+lines[1:], [lines[0].replace('reduce=','reduce=0x')]+lines[1:]):
        deny(lambda:g['gate'](a,changed,n))
    for pair in a['pairs']:
        pair['changed_f32_words']=1
        deny(lambda:g['gate'](a,lines,n))
        pair['changed_f32_words']=0
    print('simulation only',tag,result,'input control changed words',bad)
