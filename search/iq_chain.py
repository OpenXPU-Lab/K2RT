# SPDX-License-Identifier: Apache-2.0
"""Inspect externally authenticated single-expert raw records."""
import json
from hashlib import sha256
from statistics import median

from compiler.ir.schedule import Access, Target
from compiler.lowbit.iq_chain import schedule, estimate, layout, OUT
from compiler.portfolio import check as require, pin as hx
from .cost import rank


def sha(x):return sha256(x).hexdigest()


def canonical(x):return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()


def eq(a,b):return canonical(a)==canonical(b)


def features(item):
    m=item['m'];formats=item['formats'];sizes=layout(m,formats)
    for z in sizes.values():Access('GM',256,z,z+512).validate(Target())
    rows=[]
    for label,width in [('A',1),('B',m)]:
        groups=m//width
        key=sha(canonical([item['source'],formats,m,item['images'],width]))
        costs=dict(m=m,width=width,decodes=2,mac=2*groups,fold=2*m,enc=2*m,combine=1,
            compressed_bytes=sizes['graw']+sizes['draw'],decoded_write_bytes=3145728,
            logical_w_read_bytes=groups*3145728,partial_bytes=sizes['gp']+sizes['dp'],
            launches=4*m+3+2*groups,waits=1,combine_rows=8,active_rows=m)
        rows.append(dict(key=key,parents=[rows[0]['key']] if rows else [],depth=len(rows),
             family='expert57-'+'.'.join(formats),rule='scalar' if width==1 else 'gather-both',
             features=[len(rows),len(rows),*costs.values()]))
    return rows


def inner(item,record):
    mode,m,f=item['mode'],item['m'],item['formats']
    est=estimate(mode,m,f);c=est['counters']
    require(eq(est,item['estimate']) and set(item['gold'])==set(OUT) and all(map(hx,item['gold'].values())),'index')
    require(eq(record['audit'],dict(event='counter_audit',expected=c,observed=c,mismatches=[])),'audit')
    require(eq(record['postclose'],dict(event='v04_resident_close',rc=0,pending_mask=0,ambiguous_mask=0,
        pinned_mask=1,status=0,sdk=0,release_status=0,release_sdk=0,allocations=c['allocations'],releases=19,
        images=[c['bindings'],0],image_bytes=[est['code'],0])),'close')
    d=record['doc'];samples=d['phases']
    require(eq(d,dict(passed=True,closed=True,identity=item['source'],mode=mode,phases=samples,reads=est['reads'],
         counters=c,profile=False,differences=0,words=2048*m,layer=item['layer'],expert=item['expert'],
         formats=f,m=m,hashes=item['gold'])),'result')
    for v,(key,n) in zip(samples,schedule(mode,m),strict=True):
        require(len(v)==4 and eq(v[:3],[key,n,1]) and type(v[3]) is int and v[3]>0,'interval')
    return samples


def review(items,records):
    """Authenticated raw reports must be bound externally to their actual process and post-close pid."""
    require(len(items)==len(records) in (1,2),'series')
    ids=set();base=items[0]
    for mode,it,e in zip(['precision','paired'][:len(items)],items,records,strict=True):
        require(it['mode']==mode and all(eq(it[k],base[k]) for k in
           ('source','images','gold','parent','m','formats','layer','expert')),'scope')
        require(e['source']=='hardware' and e['receipt_verified'] is True and e['pid_verified'] is True and
             e['exit_ok'] is True and e['profile'] is False and eq(e['pd'],0) and eq(e['other_launches'],0)
             and e['native']=='c9ba3811e6b3291143d6a2f835883aab22db8b3281142ba901548bfe0a80c304'
             and hx(e['window']) and e['window'] not in ids and hx(e['environment']) and
             e['environment']==records[0]['environment'] and e['files']==it['manifest'] and e['tar']==it['tar']
             and e['combine_admitted'] is True and e['validated_parents']==it['parent'],'qualification')
        ids.add(e['window'])
        samples=inner(it,e)
        require(type(e['elapsed_ns']) is int and e['elapsed_ns']>=sum(v[3] for v in samples),'envelope')
    if len(items)==1:return dict(dispatch=False,review='paired')
    rows=features(base);used=samples[2:]
    times=[[v[3] for v in used if v[0]==arm] for arm in 'AB']
    a,b=map(median,times)
    delta=[(u[3]-v[3])*(1 if u[0]=='A' else -1) for u,v in zip(used[::2],used[1::2],strict=True)]
    label=dict(rows[1],status='measured',verdict='graph-review' if min(delta)>0 else 'no-win',gain=100*(1-b/a))
    return dict(cost53=label,order=rank(rows,[label]),signed_ns=delta,warm_ns=[z[3] for z in samples[:2]],
          samples_ns=times,median_ns=[a,b],rows_per_second=[base['m']*1e9/z for z in (a,b)],
          mode='resident-two-projections-swiglu-wait',dispatch=False,deploy=False)
