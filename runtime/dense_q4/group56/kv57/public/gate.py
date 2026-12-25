# SPDX-License-Identifier: Apache-2.0
"""Additional KV57 coverage gate. The original identity, physical queue, input
and retirement checks must run separately. No device operations."""
import re,json
from pathlib import Path
PAIRS=['continuous-independent-context','rollback-identical-replay',
       'rollback-after-different-tail','metadata-clear-short-to-long',
       'data-clear-long-to-short','independent-long-between-greedy','continuous-greedy-reentry']
def need(b,name):
    if not b:raise ValueError(name)
def basic(layers):
    need(layers in (22,32,42),'layers')
    steps=4 if layers==32 else 6
    teacher=[1]*steps
    short=[17]+teacher
    long=[64]*(1 if layers==32 else 2)+[1]+teacher
    return [short,long,short+teacher+[steps]+teacher+long+short,short+long+short]
def read(lines):
    pattern=r'K2RT_KV57 pd=0 calls=(\d+) rows=(\d+) half=(\d+) m1=(\d+) scan=(\d+) reduce=(\d+)'
    groups=[]
    for line in lines:
        if 'K2RT_KV57' not in line:continue
        match=re.fullmatch(pattern,line.strip(),re.ASCII)
        need(match,'unparsed KV57 line')
        c,r,h,t,s,d=map(int,match.groups())
        need(0<c==s==d and max(h,t)<=c and 2*c-t<=r<=128*(c-t)+t and r<2**64,'scale counters')
        groups.append((c,r,h,t))
    return groups
def gate(record,lines,layers,*,expected_m=None,enabled=True):
    need(layers in (22,32,42),'layers')
    got=read(lines)
    if not enabled:
        need(not got,'control enabled')
        return
    # GGML graphs include non-attention splits. Use the controller's real query
    # blocks, never derive the expected count from the candidate's own lines.
    if expected_m is None:
        need(record['meta']['suite']=='basic' and record['rows']==(48 if layers==32 else 68),'basic')
        expected_m=sum(basic(layers),[])
    need(expected_m and all(type(m) is int and 0<m<=128 for m in expected_m),'M')
    n=len(expected_m)
    need(record['runtime'] and all(not g[k] for g in record['runtime'] for k in
         ('staged','readback','weight_uploads','close','bypass')),'runtime')
    need(got and sum(c for c,r,h,t in got)==n*layers,'uncovered flash calls')
    need(sum(r for c,r,h,t in got)==layers*sum(expected_m) and
         sum(t for c,r,h,t in got)==layers*expected_m.count(1),'row totals')
    pairs=record['pairs']
    need(record['strict'] is True and [p['case'] for p in pairs]==PAIRS,'suite')
    for i,p in enumerate(pairs):
        need(p['compared_rows']==p['top1_matches']==(5 if layers==32 else 7)-int(i in (1,2)) and
             p['bitwise'] is True and p['changed_f32_words']==p['max_abs']==0,'nonexact '+p['case'])
    return dict(calls=n*layers,mask_rows=sum(r for c,r,h,t in got),
                half=sum(h for c,r,h,t in got),explicit_scale_launches=2*n*layers)
def component(index,result,plans,physical):
    need(type(index) is int and index in range(14),'index')
    plan=plans[index]
    need(plan['index']==index and plan['launches']==plan['compute_waits']==0,'case')
    need(result==dict(plan,launches=2,compute_waits=1) and
         all(type(i) is int for i in result.values()) and physical in ([2,0],[2,0,0]),'component')
if __name__=='__main__':
    import sys
    plans=list(map(json.loads,Path(sys.argv[1]).read_text().splitlines()))
    for i,plan in enumerate(plans):
        component(i,dict(plan,launches=2,compute_waits=1),plans,[2,0])
        for k in plan:
            fault=dict(plan,launches=2,compute_waits=1)
            fault[k]+=1
            try:component(i,fault,plans,[2,0])
            except ValueError:pass
            else:raise ValueError(k)
    need(len(plans)==14,'case coverage')
    print('PASS synthetic counter mutations, no device evidence')
