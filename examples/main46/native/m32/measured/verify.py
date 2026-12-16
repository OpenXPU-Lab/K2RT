# SPDX-License-Identifier: Apache-2.0
import collections as c
import hashlib
import json
from pathlib import Path
import re
import sys

def need(ok, label):
    if not ok:
        raise ValueError(label)

def queue(lines):
    zero, *rows = lines
    need(zero.split('=')[1].strip() == '0' and len(rows)==8,'queue health')
    for i,line in enumerate(rows):
        m = re.fullmatch(r'tq(\d+) : NORMAL / 0 / 0 / (\d+) / (\d+) / (\d+) / (\d+)',line)
        need(m and int(m[1])==i,'queue state')
        yield tuple(map(int,m.groups()[1:]))

def check(document):
    a,b = [document['data'][k] for k in ('cpu','hybrid')]
    req=a['request']
    need(req==b['request'] and len(req['prompt'])==60 and req['n_predict']==1 and req['cache_prompt'] is False,'request')
    need(a['weights']==b['weights'] and not a['provider'] and b['provider'],'artifacts')
    out = dict(prompt_sha256=hashlib.sha256(('\r\n'.join(map(str,req['prompt']))+'\r\n').encode()).hexdigest())
    for role,x in [('cpu',a),('hybrid',b)]:
        need(x['options']=={'-b':'64','-ub':'64','--threads':'4','--threads-batch':'4','--parallel':'1','-c':'4096'},'flags')
        need(x['retirement']==[[0,False],[0,False]],'service retirement')
        r=x['response']; t=r['timings']
        shown=[(float(ms),int(n)) for ms,n in re.findall(r'prompt eval time = +([\d.]+) ms / +(\d+) tokens',x['trace'])]
        need(shown[-1:]==[(round(t['prompt_ms'],2),60)] and t['prompt_n']==r['tokens_evaluated']==60 and t['cache_n']==0 and r['tokens_predicted']==1,'server timings')
        out[role]=dict(text=r['content'],sampled_ids=r['tokens'],prompt_tokens=60,computed_prompt_tokens=60,reused_prompt_tokens=0,prefill_ms=t['prompt_ms'],wall_ms=x['wall_reported_ms'],startup_ms=(x['ready_ns']-x['start_ns'])/1e6)
    need(a['response']['tokens']==b['response']['tokens']==[561] and a['response']['content']==b['response']['content'],'accuracy')
    need(not re.search(r'(?m)^K(?:41 |53 |46 |2RT41 )',a['trace']),'CPU provider')
    e=b['exit']; need(e['passed'] and not e['hold'] and not e['exclusive'] and e['status']=='ready' and e['holders']==0 and e['locks']==2 and e['exit']==document['origins']['hybrid/evidence/exit.json'],'device retirement')
    delta=[]
    for initial,final in zip(b['queues']['start'],b['queues']['exit']):
        d=[]
        for x,y in zip(queue(initial),queue(final)):
            need(all(p<=q for p,q in zip(x,y)),'counter decrease')
            d.append(y[0]-x[0])
        delta.append(d)
    need(len(delta)==2,'domains')
    phase='startup'
    phases={k:dict(rows=[0,0],groups=[0,0,0,0],launches=[0,0],waits=0,h2d=0,d2h=0,callbacks=0,heads=0) for k in ('startup','request')}
    source_tiles=[]; trace_tiles=[]; hit=[]; max_rows=0; grouped={}; scalars=0; pool=[0,0]
    active=c.Counter()
    for line in b['trace'].splitlines():
        if line.startswith('listening on '):
            need(phase=='startup','listener'); phase='request'
        z=phases[phase]
        f=dict(re.findall(r'(\w+)=(-?\d+)(?= |$)',line))
        def fields(*keys): return [int(f[k]) for k in keys]
        if line.startswith('K41 pool='):
            pd,n=fields('pd','bytes'); pool[pd]+=n
        elif line.startswith('K46 workspace '):
            end,n=fields('end','bytes'); need(0<end<=n,'workspace')
        elif line.startswith('K2RT41 event=top8 '):
            seq,l,status,v,n=fields('seq','layer','status','valid','rows')
            need(status==0 and v==1 and seq==sum(p['callbacks'] for p in phases.values()) and 0<n<=64,'callback')
            z['callbacks']+=1; max_rows=max(n,max_rows)
            if phase=='request': active[l]+=n
        elif line.startswith('K53 layer='):
            m=re.fullmatch(r'K53 layer=(\d+) rows=(\d+) verified=1 ids_order=([0-9a-f]+) ([0-9a-f]+)',line)
            need(m is not None,'route record')
            l,n=map(int,m.groups()[:2]); ids,order=map(bytes.fromhex,m.groups()[2:])
            rows=[tuple(ids[i:i+8]) for i in range(0,len(ids),8)]
            need(len(ids)==8*n and sorted(order)==list(range(n)) and all(len(set(r))==8 for r in rows),'permutation/Top8')
            reverse={original:i for i,original in enumerate(order)}
            need([rows[order[reverse[i]]] for i in range(n)]==rows,'inverse')
            positions=[[i for i,r in enumerate(rows) if expert in r] for expert in range(256)]
            largest=max(positions,key=len)
            orig=list(range(n))
            natural=any(set.intersection(*(set(r) for r in rows[i:i+32])) for i in range(0,n-31,16))
            expected=orig if len(largest)<32 or natural else largest[:32]+[i for i in orig if i not in largest[:32]]
            need(list(order)==expected,'stable grouping')
            cursor=0
            while cursor<n:
                first=order[cursor:cursor+32]
                common=sorted(set.intersection(*(set(rows[i]) for i in first))) if len(first)==32 else []
                selected=first if common else first[:16]
                counts=c.Counter(e for i in selected for e in rows[i])
                g=[sum((v//w)%2 if w<32 else v//w for v in counts.values()) for w in (4,8,16,32)]
                issued=36*len(selected)-sum(x*y for x,y in zip(g,(8,20,44,92)))
                source_tiles.append((phase,l,int(l>=22),len(selected),cursor,*g,issued))
                if common:
                    hit.append(dict(phase=phase,layer=l,first=cursor,ids=common,original_rows=list(selected)))
                cursor+=len(selected)
        elif line.startswith('K46 batch layer='):
            l,pd,n,first,g4,g8,g16,g32,issued,waits,tx,rx,repair,ns,status,dispatch,invalid,retire,groups=fields('layer','pd','rows','first','g4','g8','g16','g32','launches','waits','h2d','d2h','h_repair_h2d','ns','status','dispatch','invalid_h_rows','retire','groups')
            g=[g4,g8,g16,g32]
            need(groups==sum(g) and waits==4 and status==dispatch==invalid==retire==0 and tx==8256*n+repair and rx==60736*n and repair%16384==0 and 0<=repair<=16384*n,'batch limits')
            trace_tiles.append((phase,l,pd,n,first,*g,issued))
            z['groups']=[x+y for x,y in zip(z['groups'],g)]
            q=grouped.setdefault(str(l),dict(rows=0,groups=0,ns=0))
            for k,v in [('rows',n),('groups',groups),('ns',ns)]: q[k]+=v
        elif line.startswith('K41 layer='):
            pd,issued,waits,tx,rx,status=fields('pd','launches','waits','h2d','d2h','status')
            need((issued,waits,rx,status)==(36,4,60736,0) and tx in (8256,24640),'scalar')
            n=1; scalars+=1
        elif line.startswith('K44 head ns='):
            z['heads']+=1; z['waits']+=2; z['h2d']+=16384; z['d2h']+=993280
            for pd in range(2): z['launches'][pd]+=2
            continue
        else:
            continue
        if line.startswith(('K46 batch layer=','K41 layer=')):
            z['rows'][pd]+=n; z['launches'][pd]+=issued; z['waits']+=waits; z['h2d']+=tx; z['d2h']+=rx
    need(active=={l:60 if l!=39 else 1 for l in b['layers']} and source_tiles==trace_tiles,'callback and dispatch match')
    rows=[sum(z['rows'][p] for z in phases.values()) for p in range(2)]
    calc_launch=[sum(z['launches'][p] for z in phases.values()) for p in range(2)]
    waits=sum(z['waits'] for z in phases.values())
    launch=sum(calc_launch)
    need([sum(d) for d in delta]==calc_launch and f'K41 closed=1 rc=0 pd0={rows[0]} pd1={rows[1]} launches={launch} waits={waits}' in b['trace'],'physical dispatch')
    h2d=sum(z['h2d'] for z in phases.values()); d2h=sum(z['d2h'] for z in phases.values())
    h0,h1,d0=map(int,re.search(r'K41 ready .*?h2d_pd0=(\d+) h2d_pd1=(\d+) d2h=(\d+)',b['trace']).groups())
    need(f'K41 before_close report_rc=0 attempts={launch} h2d={h0+h1+h2d} d2h={d0+d2h} pending=0 ambiguous=0' in b['trace'],'transfer totals')
    peak=[max(s[p][0]*s[p][1] for s in b['hbm']) for p in range(2)]
    cap=[min(s[p][2]*s[p][1] for s in b['hbm']) for p in range(2)]
    need(all(0<pool[p]<=peak[p]<cap[p] for p in range(2)),'HBM capacity')
    out.update(phases=phases,max_callback_rows=max_rows,hits=hit,hbm_sample_peak=peak,hbm_pool_bytes=pool,hbm_capacity=cap, startup_upload=[h0,h1],startup_readback=d0)
    out['physical']=dict(rows=rows, top8_rows=sum(rows),grouped=grouped,batches=len(trace_tiles),single=scalars,heads=sum(z['heads'] for z in phases.values()),queues=delta,submissions=launch,waits=waits,hot_h2d=h2d,hot_d2h=d2h)
    out['physical'].update({f'm{w}':sum(z['groups'][i] for z in phases.values()) for i,w in enumerate((4,8,16,32))})
    return out

if __name__=='__main__':
    print(json.dumps(check(json.loads(Path(sys.argv[1]).read_text(encoding='utf8'))),indent=2))




