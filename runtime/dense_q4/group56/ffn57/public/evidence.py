# SPDX-License-Identifier: Apache-2.0
"""No SDK. Aggregate exact M1 FFN/QKV checks or verify new paired timings.
Run against the owner's read-only directory, retain only compact public fields."""
import argparse, hashlib, json, re
from pathlib import Path

STACK={
 'libk2rt.so':'0de64c1a01716e52fd7aad35e34c413812c40d646e4dd60a0a91f86950440e8f',
 'libxpuapi.so':'e97dc7d2ce0f34df8d6584d1e9eb49e22344ce55c2cd2dcc9ff0e9ca88bff0f5',
 'libxpurt.so.1':'9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0'}
COMMON=('edf77ff1b4c27b52abaa3c99b03ea1057f64e6dbbc29c2cf5f263afc71c949e6',
        '29692bddfd0e32cee3ba72d8cc24521a8630e1aa3c5e702fb7c1dbc9131552f1')
VARIANTS=('duo','tail0','tail1')
LAUNCH={'ffn':(21,22,20),'qkv':(13,14,12)}
ORDER='ABCABBABAABBCCBCBBCACCACAAC'
def need(v,msg):
    if not v:raise ValueError(msg)
def digest(x):return hashlib.sha256(x).hexdigest()
def valid(s):return type(s) is str and bool(re.fullmatch('[a-f0-9]{64}',s))
def bound(v):return type(v) is int and 0<v<2**63
def canonical(x):return json.dumps(x,sort_keys=True,separators=(',',':')).encode()
def pairs(events):
    need(len(events)==len(ORDER) and ''.join(x for x,_ in events)==ORDER and
         all(bound(ns) for _,ns in events),'event order')
    result=[]
    for start in range(3,len(ORDER),4):
        chunk=events[start:start+4]
        a,b=sorted(set(x for x,_ in chunk))
        ns=[sum(t for x,t in chunk if x==k) for k in (a,b)]
        result.append(dict(order=ORDER[start:start+4],base=a,new=b,base_ns=ns[0],new_ns=ns[1],
                           delta_pct=100*(ns[1]-ns[0])/ns[0]))
    return result

def check(x,v,kind,width,timing):
    ff=kind=='ffn'
    order=ORDER if timing else 'ABC'
    need((('ff' in x)==ff) and (('kv' in x)!=ff) and x['m']==1 and x['check'] is (not timing)
         and x['ff' if ff else 'kv']==width and (not ff or x['xdnn_glu'] is True),'shape')
    need(x['same_words_per_comparison']==(3*width+2048 if ff else 2560),'words')
    need(x['runs']==len(order)==len(x['events']) and
         all(k==o and bound(t) for (k,t),o in zip(x['events'],order)),'runs')
    if v=='duo':
        need(x['arms']==['original','capture','duo'] and x['projection_waits']==[3,3,2]
             and x['duo']==[0,0,1] and x['slot57']==([3,2,2] if ff else [3,1,1])
             and x['slot59']==([2,2,1] if ff else [3,3,2]),'duo counters')
    else:
        pair=int(v[-1])
        need(x['arms']==['original','segmented','tail'] and type(x['pair']) is int and x['pair']==pair,
             'tail pair')
        q,z,g=(2,1,2-pair) if ff else (1,0,3-pair)
        n=q+g+2*z
        expected=[[0]*8 if k=='A' else [i,n,n,g+2*z if k=='B' else 1,q,g,z,z]
                  for i,k in enumerate(order,1)]
        need(canonical(x['reports'])==canonical(expected),'drains or op counts')
    return pairs(x['events']) if timing else []

def collect(path,timing=False,tags=('m','t'),variants=VARIANTS):
    rows=[]
    boots=set()
    for tag in tags:
        for v in variants:
            idx=VARIANTS.index(v)
            def suite(phase):
                raw=(path/f'st56{v}{tag}{phase[0]}.json').read_bytes()
                a=json.loads(raw)
                need(a['deploy'] is False and (a['variant'],a['tag'],a['phase'])==(v,tag,phase) and
                     set(a['results'])=={'ffn','qkv'},'suite')
                return digest(raw),a['results']
            source,checks=suite('check')
            if timing:ts,times=suite('timing')
            for kind in ('ffn','qkv'):
                ref=json.loads((path/f'n55chain56{kind}{tag}1c.json').read_bytes())
                width=256 if kind=='qkv' else (6144 if tag=='m' else 5632)
                keys={'q','k','v'} if kind=='qkv' else {'gate','up','h','y'}
                item=checks[kind]['record']
                c=item['contract']
                need(ref['phase']=='check' and c['parent']==ref['receipt'] and
                     all(c[k]==ref['contract'][k] for k in ('model','m','width','kind','w','x','inputs')),
                     'wrong parent')
                need((c['m'],c['width'],c['kind'],c['variant'])==(1,width,kind,v) and len(c['w'])==3
                     and all(map(valid,[c['model'],c['inputs'],c['x'],c['parent'],*c['w']])),'inputs')
                need(c['pins']==dict(STACK,**{'libkunlunk200.so.0':COMMON[int(idx!=0)]}) and
                     c['runner']=='b9e12ca1ab8238f9d6f3fa1848cd2f9d598141db97f6b7502be5a9e2a13ac115' and
                     c['trial']=='20f09e84873351393d0c46092b8e2122fc3894428976e2eac4a77d4308f6dcd9' and
                     c['bundle']=='957398e943bcaa2449fd2de5570d569c2be088241d83a530a2539e321008addd'
                     and (idx==0 or c['pair']==idx-1),'component build')
                need(item['phase']=='check' and item['deploy'] is False and valid(item['receipt']) and
                     item['words']==ref['words'] and set(item['words'])==keys and
                     all(map(valid,item['words'].values())),'parent outputs')
                boots.add(item['boot'])
                count=LAUNCH[kind][idx]
                need(item['launches']==count,'physical check')
                out=item['output']
                check(out,v,kind,width,False)
                row=dict(variant=v,tag=tag,kind=kind,width=width,parent=c['parent'],source=source,
                    receipt=item['receipt'],word_digest=digest(canonical(item['words'])),
                    input_digest=digest(canonical([c['model'],*c['w'],c['x']])),
                    launches=count,words=out['same_words_per_comparison'],arena_peak=out['arena_peak'],
                    workspace_hbm=out['workspace_hbm'],workspace_l3=out['workspace_l3'],
                    schedule={k:out[k] for k in ('slot57','slot59','projection_waits','duo','reports') if k in out})
                if timing:
                    t=times[kind]['record']
                    boots.add(t['boot'])
                    need(t['phase']=='timing' and t['deploy'] is False and valid(t['receipt']) and
                         t['contract']==c and t['launches']==count*9 and
                         t['words']=={k:item['words'][k] for k in (keys if kind=='qkv' else {'y'})},'timing inputs')
                    row.update(time_source=ts,time_receipt=t['receipt'],events=t['output']['events'],
                               pairs=check(t['output'],v,kind,width,True))
                rows.append(row)
    need(len(boots)==1 and valid(next(iter(boots))),'boot')
    return dict(schema=1,phase='timing' if timing else 'check',rows=rows,check_launches=sum(r['launches'] for r in rows),
                comparisons=sum(2*r['words'] for r in rows))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('incoming',type=Path)
    p.add_argument('--timing',action='store_true')
    p.add_argument('--tag',choices=('m','t'))
    p.add_argument('--variant',choices=VARIANTS)
    p.add_argument('--out',type=Path)
    a=p.parse_args()
    result=collect(a.incoming,a.timing,[a.tag] if a.tag else ('m','t'),[a.variant] if a.variant else VARIANTS)
    doc=json.dumps(result,sort_keys=True,indent=2)+'\n'
    if a.out:
        with a.out.open('x',encoding='ascii',newline='\n') as stream:stream.write(doc)
        print(len(result['rows']),result['check_launches'],result['comparisons'],digest(doc.encode()))
    else:print(doc,end='')
