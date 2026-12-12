"""Replay fixed-shape events without an SDK, running worker or model framework."""
from functools import lru_cache
import json
from pathlib import Path
import re
import struct
import sys
from replay import read,require,sha,oracle

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'runtime/pool'))
PINS={'cases.bin':'4821a3ffc6a0e87f3c838da34824eb2178938a719337a71a7b8cee4314f447b7',
      'fleet.py':'903cc9bee082c97f69ce05854f4eafb15373b9a23d56e11918f6794b627c382d',
      'k2rt-sched-0':'a4984ab7843a794b3feb03d6ee9f0d8a99714ab8f9255f6c5f6554f3fa4d18e6',
      'k2rt-sched-1':'f116a30fab9c87087edb03e3b2c69c21b44345b47c6300c588d8a10938092d2d',
      'libk2rt.so':'4e6751ac40125e882c67f70b4e878709f3fea52c31ccdd8ba8e96cefdaa18288'}

@lru_cache(maxsize=2)
def load(path):
    b=path.read_bytes()
    require(sha(b)==PINS['cases.bin'] and len(b)==6208+1797*257,'dataset')
    return b

@lru_cache(maxsize=1797)
def sample(path,index):
    b=load(path)
    row=b[6208+index*257:6208+(index+1)*257]
    tmp,y=oracle(row[:64],b[:4096],b[4096:4160],b[4160:6208])
    require(tmp+y==row[65:],'scalar oracle')
    return row[64],tmp,y

def bindings(path,count):
    lines=[line for line in path.read_text().splitlines() if line.startswith(('KL1 code ','KL1 bind '))]
    require(len(lines)==4*count,'code evidence count')
    for start in range(0,len(lines),4):
        addresses=[]
        handles=[]
        for i,(raw,size) in enumerate(((500,512),(340,384))):
            match=re.fullmatch(f'KL1 code stage={i} address=0x([0-9a-f]+) payload={raw} extent={size} readback=pass',lines[start+i])
            require(match is not None,'image readback')
            addr=int(match[1],16)
            require(addr>0 and addr%64==0,'code alignment')
            bound=re.fullmatch(f'KL1 bind stage={i} address=0x{addr:x} bytes={size} pc=0 words=6 hash=0 on_xpu=1 handle=0x([0-9a-f]+) status=0',lines[start+2+i])
            require(bound is not None,'function registration')
            addresses.append((addr,addr+size))
            handles.append(int(bound[1],16))
        (a,b),(c,d)=sorted(addresses)
        require(b<=c and min(handles)>0 and handles[0]!=handles[1],'distinct code and functions')

def other_case(folder,spec,manifest):
    mode=spec['mode']
    if mode=='pooled':
        import importlib.util
        from fleet_gate import POOLED_FILES
        require(all(manifest['files']['pooled/'+k]==d for k,d in POOLED_FILES.items()) and
                manifest['runtime_files'][1]['sha256']=='a4b161ca8747c9ca6d39c8a4ce631fb6712044234cea5a98d35095eaaf11c90e','pool or SDK library')
        where=importlib.util.spec_from_file_location('pool_verify',ROOT/'runtime/pool_compute/verify.py')
        module=importlib.util.module_from_spec(where)
        where.loader.exec_module(module)
        data=module.verify(folder,spec['stage'],spec['pd'],spec['profile'])
        require(data['pid']==read(folder/'run.json')['pid'],'owner PID')
        return data
    if mode in ('packed','transport'):
        from fleet_gate import PACKED_FILES, TRANSPORT_FILES, SDK_BINS
        pins=PACKED_FILES if mode=='packed' else TRANSPORT_FILES
        expected={mode+'/'+k:v for k,v in pins.items()}
        if mode=='transport' and spec['n']:expected['fc/k2rt-fc']=SDK_BINS['fc']
        require(expected=={k:v for k,v in manifest['files'].items() if not k.startswith('guard-')},'bundle identities')
        if mode=='packed':
            sys.path.insert(0,str(ROOT/'tensor/packed/host'))
            import verify_packed
            require(manifest['runtime_files'][1]['sha256']=='338c34b423a37327ae73cf312e77e8407b78c8e66f0bcdbf49a4c0e2d8986818','crypto library')
            return verify_packed.verify(folder,spec['argv'][1],spec['profile'])
        sys.path.insert(0,str(ROOT/'runtime/transport'))
        import transfer
        out=transfer.verify(folder,spec['profile'])
        require(out==read(folder/'stdout.log'),'transport summary')
        return out
    if mode=='pool':
        import pair
        out=pair.verify(folder)
        require(out==read(folder/'stdout.log'),'pool summary')
        return out
    dataset=folder.parents[2]/'scheduler/release/cases.bin'
    require(all(manifest['files']['sched/'+k]==d for k,d in PINS.items()),'scheduler identity')
    report=read(folder/'summary.json')
    require(report==read(folder/'stdout.log') and report['mode']==mode and
            report['dataset']==PINS['cases.bin'] and report['clock']=='CLOCK_MONOTONIC' and
            report['transport']=='host-staged' and report['capacity_bytes']==8000,'process summary')
    events=[json.loads(line) for line in (folder/'events.jsonl').read_bytes().splitlines()]
    pds=(0,1) if mode=='dual' else (int(mode[-1]),)
    count=spec['n'] or 1
    require(report['count']==count and report['offset']==spec['offset'],'workload')
    require([row['event'] for row in events]==['begin']+['ready']*len(pds)+['plan']+['result']*count+['exit']*len(pds),'event sequence')
    jobs=range(spec['offset'],spec['offset']+count)
    plan={str(pd):list(jobs)[i::len(pds)] for i,pd in enumerate(pds)}
    require(events[1+len(pds)]['assignments']==plan,'scheduler map')
    pid={}
    for i,pd in enumerate(pds):
        ready,exitrow=events[1+i],events[-len(pds)+i]
        pid[pd]=ready['pid']
        require(ready==dict(event='ready',pid=pid[pd],pd=pd,pci=256,model=0,status=0) and
                exitrow==dict(event='exit',pid=pid[pd],pd=pd,status=0,extra=''),'worker identities')
        bindings(folder/f'pd{pd}.stderr',len(plan[str(pd)]))
    require(len(set(pid.values()))==len(pid),'distinct worker processes')
    require(report['artifacts']=={k:d for k,d in PINS.items() if k in ('fleet.py','libk2rt.so') or k in [f'k2rt-sched-{pd}' for pd in pds]},'launch hashes')
    correct=0
    scores=bytearray()
    rows=events[2+len(pds):-len(pds)]
    first,end=report['start_ns'],report['end_ns']
    active=int(bool(spec['n']))
    overlap=0
    for index,(job,row) in enumerate(zip(jobs,rows,strict=True)):
        pd=pds[index%len(pds)]
        label,tmp,y=sample(dataset,job)
        attrs=dict(job=job,pd=pd,pid=pid[pd],generation=index//len(pds)+1,status=0,close_status=0,
            code_verified=1,guards=active,allocations=7,frees=7,launches=2*active,stream_waits=active,
            upload_waits=1,h2d_bytes=8000,d2h_bytes=896+7232*active,consumed=1,primary=0,failed=0,
            channel=0,ambiguous=0,drain_error=0,release_error=0,release_mask=0,allocated_mask=0,
            uploaded_mask=0,tmp=tmp.hex() if active else '',y=y.hex() if active else '')
        require(all(row[k]==v for k,v in attrs.items()),'worker evidence '+str(job))
        require(first<=row['start_ns']<row['end_ns']<=end and row['stream']>0,'monotonic timestamps')
        if index>=len(pds):
            prev_wave=(index//len(pds)-1)*len(pds)
            require(max(r['end_ns'] for r in rows[prev_wave:prev_wave+len(pds)])<=row['start_ns'],'wave fence')
        if len(pds)==2 and index%2:
            prev=rows[index-1]
            overlap+=int(max(prev['start_ns'],row['start_ns'])<min(prev['end_ns'],row['end_ns']))
        if active:
            scores.extend(y)
            correct+=max(range(10),key=struct.unpack('<32i',y).__getitem__)==label
    require(report['wall_ns']==end-first>0 and report['completed']==spec['n'] and
            report['correct']==correct and report['result_sha256']==sha(scores) and
            report['launches']=={str(pd):spec['expected'][pd] for pd in pds} and
            report['requests_per_second']==spec['n']*1e9/(end-first),'numerator or wall')
    return dict(completed=spec['n'],correct=correct,wall_ns=end-first,requests_per_second=report['requests_per_second'],
                result_sha256=sha(scores),worker_overlap_waves=overlap,per_pd={k:len(v) for k,v in plan.items()})
