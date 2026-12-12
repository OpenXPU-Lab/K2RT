"""Only exact, completed submissions may produce a passing trace receipt."""
import csv
from inspect_kl1 import validate,layout,require


def verify_trace(path,profile,graphs,*,batch=False,audit=True):
    plan=validate(layout(profile))
    sizes=plan['slots']
    with path.open(encoding='ascii',newline='') as f:
        rows=list(csv.DictReader(f))
    ops=[]
    end=0
    for r in rows:
        require(end<=int(r['start_ns'])<=int(r['end_ns']) and not int(r['rc']),'failed SDK call or time order')
        end=int(r['end_ns'])
        ops.append((r['op'],*[int(r[t]) for t in 'abc']))
    require(len(ops)>=27 and (graphs or audit),'incomplete audit')
    stream=ops[1][1]
    ptr=[b for op,a,b,c in ops if op=='alloc']
    handles=[c for op,a,b,c in ops if op=='bind']
    require(stream>0 and len(handles)==len(set(handles))==2 and min(handles)>0,'stream or functions')
    require(len(ptr)==7 and all(p>0 and p%64==0 for p in ptr),'allocation set')
    mem=sorted(zip(ptr,sizes))
    require(all(p+s<=q for (p,s),(q,_) in zip(mem,mem[1:])),'overlap')
    expected=[('device',1,0,0),('create',stream,0,0)]
    for i in range(2):
        for op in ('alloc','H2D'):
            expected.append((op,sizes[i],ptr[i],0))
    for op in ('alloc','H2D'):
        expected.extend((op,sizes[i],ptr[i],0) for i in range(2,7))
    expected.append(('wait',0,0,0))
    if audit:
        expected.extend(('D2H',sizes[i],ptr[i],0) for i in range(2))
    expected.extend(('bind',ptr[i],sizes[i],handles[i]) for i in range(2))
    for _ in range(graphs):
        for stage in range(2):
            expected.append(('config',4,16,stream))
            expected.extend(('arg',8,8*j,ptr[2+2*stage+j]+64) for j in range(3))
            expected.append(('launch',handles[stage],0,0))
        if not batch:
            expected.extend([('wait',stream,0,0),('D2H',sizes[-1]-128,ptr[-1]+64,0)])
    if graphs:
        if batch: expected.append(('wait',stream,0,0))
        # Audit readback order may differ across adapters; each complete slot occurs once.
        idx=len(expected)
        require(sorted(ops[idx:idx+5])==sorted(('D2H',sizes[i],ptr[i],0) for i in range(2,7)),'all guarded readbacks')
        expected.extend(ops[idx:idx+5])
    idx=len(expected)
    require(sorted(ops[idx:idx+7])==sorted(('free',p,0,0) for p in ptr),'each address freed once')
    expected.extend(ops[idx:idx+7])
    expected.append(('destroy',stream,0,0))
    require(ops==expected,'forbidden allocation order, transfer, launch, wait or argument')
    return dict(profile=profile,graphs=graphs,launches=2*graphs,upload_waits=1,
                stream_waits=int(bool(graphs)) if batch else graphs,code_readback=audit,
                H2D=sum(sizes),D2H=sum(a for op,a,b,c in ops if op=='D2H'),matched_frees=7,
                physical_code=sizes[:2],events=len(ops))
