# SPDX-License-Identifier: Apache-2.0
"""Additional PP57 admission and coverage checks. No modification of raw counters."""
import re,copy
FIELDS='attempts misses hits kv ff root_x root_y borrowed waits'.split()
def need(ok,msg):
    if not ok:raise ValueError(msg)
def parse(lines):
    rows=[]
    for line in lines:
        if 'K2RT_PP57' not in line:continue
        tag,*items=line.split()
        need(tag=='K2RT_PP57' and not rows,'bad PP57 tag or duplicate')
        d={}
        for item in items:
            m=re.fullmatch('([a-z_]+)=(0|[1-9][0-9]{0,19})',item)
            need(m and m[1] not in d and int(m[2])<2**64,'PP57 field')
            d[m[1]]=int(m[2])
        need(set(d)==set(FIELDS),'malformed PP57 receipt')
        rows.append(d)
    return rows

def one(a,enabled,ffn57,*,mode='0',scratch=True,model=True,fallback=False):
    s=a['status']
    g,=s['group']
    r,=s['runtime']
    q,=s['share']
    rows=s['pp57']
    need(len(rows)==int(enabled),'missing or unexpected PP57')
    h=s['ffn57'][0]['hits'] if s['ffn57'] else 0
    count=0
    if enabled:
        v,=rows
        need(set(v)==set(FIELDS) and all(type(z) is int and 0<=z<2**64 for z in v.values()),'PP fields')
        count=v['hits']
        need(count==v['kv']+v['ff']==v['attempts']==v['waits'] and not v['misses'],'partial PP')
        need((fallback and not count) or (not fallback and count and v['kv'] and v['ff']),'PP coverage')
        need(v['borrowed']==model*count and v['root_x']==v['root_y']==scratch*count,'PP proof')
        need(fallback or not (r['prepared_pp'] or r['prepared_m1']),'unowned projections remain')
        if not fallback:
            # This validation workload uses one complete PP per prompt and last-row gather.
            prompts=len(a['cases'])
            need(g['capture_pp']==v['ff']+prompts+v['ff'] and
                 v['kv']==2*(prompts+v['ff']),'unexpected PP branch counts')
    need(g['dense_submissions']==r['ordinary_pp']+r['ordinary_m1']+g['grouped']+3*h+count and
         g['dense_submissions']+r['prepared_pp']+r['prepared_m1']==r['workspace_calls'] and
         q['prepared_matmuls']==2*g['kv']+r['prepared_pp']+r['prepared_m1']+count,'PP conservation')
    # Reuse the independent FFN checks on a private, normalized copy. PP is still
    # a prepared Common operation even after registration by the Dense owner.
    b=copy.deepcopy(a)
    b['status']['runtime'][0]['prepared_pp']+=count
    b['status']['group'][0]['dense_submissions']-=count
    return dict(ffn=ffn57.one(b,mode,scratch=scratch,model=model,fallback=fallback),
                native=g['dense_submissions'],pp=count)

def review(a,lines,enabled,ffn57,scratch56,model56,*,mode='0',mib,model=True,fallback=False):
    lines=list(lines)
    for k,v in dict(ffn57.parse(lines),pp57=parse(lines)).items():
        need(k not in a['status'] or a['status'][k]==v,'changed '+k)
        a['status'][k]=v
    a['scratch']=scratch56.audit(lines,disabled=not mib)
    if mib:need(a['scratch']['capacity']==mib<<20,'capacity')
    a['ownership']=model56.check(lines,disabled=not model)
    return one(a,enabled,ffn57,mode=mode,scratch=bool(mib),model=model,fallback=fallback)

def verify(a,b,ffn57,**kw):
    off=one(a,False,ffn57,**kw)
    on=one(b,True,ffn57,**kw)
    for k in ('boot','ctx','ub','mode','cases','launches'):need(a[k]==b[k],'changed '+k)
    for k in ('engine','model','ids','pins'):need(a['meta'][k]==b['meta'][k],'changed '+k)
    x,y=a['status'],b['status']
    for k in ('ffn57','group_proof'):need(x[k]==y[k],'changed '+k)
    need(off['native']+on['pp']==on['native'] and off['ffn']==on['ffn'],'lost prepared')
    for k,skip in [('group',('dense_submissions',)),('runtime',('prepared_pp',)),
                   ('share',('prepare_ms','quant_ms'))]:
        u,v=x[k][0],y[k][0]
        need(set(u)==set(v) and all(u[j]==v[j] for j in u if j not in skip),'counter drift '+k)
    return {'off':off,'on':on}
