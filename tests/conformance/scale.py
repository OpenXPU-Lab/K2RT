"""Offline replay of post-baseline windows. Python 3.10+, no SDK, SSH or device access."""
import os
from pathlib import Path
import argparse
import csv
import json
import re
import statistics
import struct
import sys
from replay import sha,require,read,check_delta,fixture
from verify_window import frame,same_host,delta
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/admission'))
from inspect_kl1 import RETIRED
from trace_gate import verify_trace
from transfer64 import LINE
from allgather64 import check_rank,samples

SEQUENCE={'fixed-audit-01':0,'int4-01':8,'queue-audit-01':0,'queue-batch-01':4,
          'rows-audit-01':0,'rows-single-01':2,'rows-controls-01':8,'rows-pairs-01':72,
          'transfer-01':0,'torch-storage-01':0,'torch-classify-01':6,'opencl-01':4,
          'endpoint-01':72,'triton-01':4,'allgather-01':0,'sdnn-copy-01':0}
SDK=(os.environ["K2RT_SDK_ROOT"] + '/xre/so/libxpurt.so.1')
FIXED=['f9854a7da7069777e189e876326fb501311317f5c2a5aa1bea0de9315a74851e',
        'ddf0f788cd0380e6b90d7e1caa3f411c8325e3cdd724259b19feeb9615185a69']
ROWS=['b34bc9e5cea13754b3df2c894d599a312a447ea96e6d2e7e2f2c042c4ac95d93',
       '90d8715d5b103023621b4903e561e879a0978963311f74ba926b78c7963b13de']
ORT='bbb29d9c76d2ae99ab6fb4c4a3a40dab58ec69f28a0175536361bed7f5d30e40'


def tiles(b,width):
    require(len(b)==16*width,'logical tensor')
    return b''.join(b[j:j+width]+bytes(64-width) for j in range(0,len(b),width))


def compare(f,sample,physical=False):
    tmp,y=fixture(sample)
    require((f/'tmp.bin').read_bytes()==tmp and (f/'y.bin').read_bytes()==y,'projection values')
    if physical:
        require((f/'tmp.physical.bin').read_bytes()==tiles(tmp,4) and
                (f/'y.physical.bin').read_bytes()==tiles(y,8),'physical outputs or nonzero tails')
    return y


def times(f,n,size):
    with (f/'timing.csv').open(encoding='ascii',newline='') as fp: rows=list(csv.DictReader(fp))
    require(len(rows)==n,'count')
    result=[]
    for i,r in enumerate(rows):
        require(r['kind']==('hot' if i else 'cold') and [int(r[k]) for k in ('sample','launches','waits','h2d_bytes','d2h_bytes')]==[i,2,1,0,size],'counters')
        t={k:int(r[k]) for k in ('submit_ns','wait_ns','run_ns','d2h_ns','wall_ns')}
        require(min(t.values())>0 and t['wall_ns']>=t['run_ns']+t['d2h_ns'] and t['run_ns']>=t['submit_ns']+t['wait_ns'],'interval')
        result.append(t)
    return result


def verify_case(name,case,f,fixtures):
    label=case['label']
    err=(f/'stderr.log').read_text()
    out=(f/'stdout.log').read_text()
    require(all(s in out for s in case.get('stdout_contains',[])) and all(s in err for s in case.get('stderr_contains',[])),'process output')
    if name!='allgather-01':
        require('XPURT '+SDK+' loaded' in err,'loaded SDK')
    for k,v in case['readbacks'].items():
        require(re.fullmatch(r'[a-z0-9-]+(?:\.physical)?\.bin',k) and sha((f/k).read_bytes())==v,'raw output '+k)
    result={}
    if name in ('fixed-audit-01','queue-audit-01','queue-batch-01'):
        batch=name=='queue-batch-01'
        result=verify_trace(f/'xre.csv','fixed',2 if batch else 0,audit=True,batch=batch)
        if batch:
            compare(f,fixtures/'test-0000')
            require('wrong_generation=-1 stale_tail=-1 early_close=-3' in out,'ticket refusal')
        else:
            require(not list(f.glob('*.bin')),'unexpected output')
    elif name.startswith('rows-'):
        profile='fixed' if label.endswith('-fixed') else 'rows16'
        traced=name!='rows-pairs-01'
        audit=name in ('rows-audit-01','rows-single-01')
        graphs={'rows-audit-01':0,'rows-single-01':1,'rows-controls-01':1,'rows-pairs-01':9}[name]
        state=read(f/'state.json')
        tiled=profile=='rows16'
        code,data,output=(1728,8960,1024) if tiled else (896,7104,128)
        require([state[k] for k in ('status','close_status','failed','release_mask','allocated_mask','uploaded_mask','ambiguous','primary','drain_error','release_error')]==[0]*10,'errors')
        require([state[k] for k in ('allocations','frees','pd','consumed','guards','code_verified','launches','stream_waits','upload_waits','h2d_bytes','d2h_bytes')]==
               [7,7,1,1,bool(graphs),audit,2*graphs,graphs,1,code+data,(code if audit else 0)+(data if graphs else 0)+graphs*output],'state')
        require((f/'xre.csv').exists()==traced and state['route']==case['argv'][1],'route')
        if traced:result['trace']=verify_trace(f/'xre.csv',profile,graphs,audit=audit)
        if graphs:
            y=compare(f,fixtures/('test-0002' if label.endswith('-0002') else 'test-0000'),tiled)
            require(all((f/f'sample-{i:03}.bin').read_bytes()==y for i in range(graphs)),'sample readback')
            values=times(f,graphs,output)
            if graphs>1:result.update(hot_median_ns={k:statistics.median(v[k] for v in values[1:]) for k in values[0]},first_ns=values[0]['wall_ns'])
    elif name in ('int4-01','triton-01','torch-classify-01','endpoint-01'):
        index=0 if label.endswith('0000') else 2
        tmp,y=fixture(fixtures/f'test-{index:04}')
        require((f/'y.bin').read_bytes()==y*(9 if name=='endpoint-01' else 1),'full scores')
        result['predicted']=max(range(10),key=struct.unpack('<32i',y).__getitem__)
        if name=='torch-classify-01':
            require((f/'tmp.bin').read_bytes()==tmp,'hidden layer')
        if name=='triton-01':
            require(read(f/'stdout.log')==dict(mode='library',route=label,rows=1,k=64,cols=32,checked=32),'TTIR range')
        if name=='endpoint-01':
            doc=json.loads(out)
            libs=FIXED if label.endswith('fixed') else ROWS
            require([doc['loaded'][k] for k in ('libk2rt-kl1.so','libk2rt.so','libk2rt-ort.so')]==libs+[ORT],'live mappings')
            ns=doc['request_ns']
            require(len(ns)==9 and min(ns)>0 and doc['init_ns']>0 and doc['sha256']==sha(y*9),'endpoint results')
            result.update(init_ns=doc['init_ns'],first_ns=ns[0],hot_median_ns=statistics.median(ns[1:]))
    elif name=='opencl-01':
        result['values']=list(struct.unpack('<3i',(f/'y.bin').read_bytes()))
        require(result['values']==[-8200,-6054,-3908],'OpenCL 1x4x3')
    elif name=='transfer-01':
        src=int(label[-1])
        result=read(f/'transfer.json')
        payload=bytes((j*37+19+src*113)%256 for j in range(64))
        raw=[LINE.fullmatch(s) for s in err.splitlines() if s.startswith('owned ')]
        require((f/'destination.bin').read_bytes()==payload and result['kind']=='host-staged' and
                result['source']==src and result['destination']==1-src and len(raw)==2 and
                [int(m[1]) for m in raw]==[src,1-src] and len({m[2] for m in raw})==2,'transport')
        for rec,m in zip(result['endpoints'],raw,strict=True):
            require((rec['pd'],rec['pid'],rec['addr'],rec['sha256'])==(int(m[1]),int(m[2]),m[3],sha(payload)),'worker')
    elif name=='allgather-01':
        result=read(f/'allgather.json')
        require(len(result['ranks'])==2 and len({q['pid'] for q in result['ranks']})==2,'two ranks')
        for rank,r in enumerate(result['ranks']):
            directory=f/f'rank{rank}'
            require(check_rank(directory,rank,r['pid'])==r and 'XPURT '+SDK+' loaded' in (directory/'stderr.log').read_text(),'rank SDK')
            require((f/f'rank{rank}.bin').read_bytes()==b''.join(samples()),'rank bytes')
    elif name=='torch-storage-01':
        require('3 typed round trips' in out,'storage check')
    elif name=='sdnn-copy-01':
        payload=(f/'roundtrip.bin').read_bytes()
        require(sha(payload)=='8c51df8c15bee41cb8f48b100e693d7160178117c2102e6e372737a8c87ba191','entire guarded transfer')
        code=payload[64:64+4056]
        require(sha(code)=='39bbdbf87e48e8bda1f5713de1795d7078763209a1f1712759b85392f87eb63d','original SDNN image')
        pieces=[code+bytes(40),struct.pack('<8192h',*[i%255-127 for i in range(8192)]),
                struct.pack('<4096h',*[(13*i+7)%255-127 for i in range(4096)]),b'\xcc'*32768]
        expected=[bytes([160+i])*64+p+bytes([80+i])*64 for i,p in enumerate(pieces)]
        require(payload==b''.join(expected),'guards and zero tail')
        with (f/'xre.csv').open(encoding='ascii',newline='') as fp:
            rows=list(csv.DictReader(fp))
        require(all(int(r['rc'])==0 and int(r['start_ns'])<=int(r['end_ns']) for r in rows),'copy status')
        ops=[(r['op'],int(r['a']),int(r['b'])) for r in rows]
        stream=ops[1][1]
        ptr=[b for op,a,b in ops if op=='alloc']
        require(stream>0 and len(ptr)==4,'stream or allocations')
        exact=[('device',1,0),('create',stream,0)]
        alloc=[]
        for base,b in zip(ptr,expected,strict=True):
            n=len(b)
            require(0<base<=2**64-n and base%64==0 and base%2**32+n<=2**32 and
                    all(end<=base or base+n<=start for start,end in alloc),'range')
            alloc.append((base,base+n))
            exact.extend([('alloc',n,base),('H2D',n,base),('wait',0,0),('D2H',n,base)])
        exact.extend([('free',base,0) for base in reversed(ptr)]+[('destroy',stream,0)])
        require(exact==ops,'unexpected SDK operation')
        result=dict(bind=0,launches=0,bytes_each_way=len(payload),guarded_sizes=list(map(len,expected)),matched_frees=4)
    else:raise ValueError('unknown profile '+name)
    return result


def audit(device,fixtures,sequence=None):
    sequence=sequence or SEQUENCE
    initial=current=read(device/'initial.json')
    require(initial['status']=='ready' and initial['pci']['bdf']=='0000:01:00.0' and initial['pci']['driver']=='kunlun','initial endpoint')
    windows={}
    for name,expected in sequence.items():
        pre=read(device/(name+'-before.json'))
        post=read(device/(name+'-after.json'))
        manifest=read(device/(name+'.json'))
        folder=device/name
        summary=read(folder/'summary.json')
        require(summary['status']=='pass' and summary['safe_to_release'] is True and name==manifest['run_id']==summary['run_id'],'status')
        require(summary['manifest']['sha256']==sha((device/(name+'.json')).read_bytes()),'manifest digest')
        root=summary['manifest']['path'].rsplit('/',1)[0]
        require({row['path']:row['sha256'] for row in summary['files']}=={root+'/'+k:v for k,v in manifest['files'].items()} and
                not RETIRED.intersection(manifest['files'].values()),'executed identities')
        require(initial['shared_locks']==summary['locks']==manifest['shared_locks'] and len(summary['locks'])==2,'dual locks')
        require(initial['sdk']==pre['sdk']==post['sdk'] and pre['shared_locks']==post['shared_locks']==initial['shared_locks'],'preflight')
        require(initial['pci']==pre['pci']==post['pci']==manifest['pci'],'PCI')
        for snap in (pre,post):
            same_host(snap,initial)
            require(snap['status']=='ready','terminal health')
        check_delta(delta(current,pre),0)
        current=first=frame(folder/'before',initial)
        check_delta(delta(pre,current),0)
        results={}
        for case,rec in zip(manifest['cases'],summary['cases'],strict=True):
            path=folder/case['label']
            require(rec==read(path/'run.json') and rec['returncode']==0 and not rec.get('watchdog') and
                    'LD_PRELOAD' not in rec['env'],'actual exit')
            require(rec['argv']==[root+'/'+case['argv'][0],*case['argv'][1:]] and case['argv'][0] in manifest['files'],'actual binary')
            before=frame(path/'before',initial)
            check_delta(delta(current,before),0)
            samples=[path/'after',*sorted(path.glob('drain-*'))]
            for p in samples[:-1]:frame(p,initial,idle=False)
            current=frame(samples[-1],initial)
            observed=delta(before,current)
            check_delta(observed,case['expected_pd1_tasks'])
            require(observed==rec['task_issued_delta'],'case counters')
            require(case['label'] not in results,'duplicate case')
            results[case['label']]=verify_case(name,case,path,fixtures)
        last=frame(folder/'after',initial)
        check_delta(delta(current,last),0)
        check_delta(delta(last,post),0)
        change=delta(first,last)
        check_delta(change,expected)
        require(change==summary['device_delta'],'window counters')
        windows[name]=dict(pd1_tasks=expected,cases=results)
        current=post
    total=sum(sequence.values())
    change=delta(initial,current)
    check_delta(change,total)
    return dict(status='pass',boot=initial['boot_id'],terminal=current['time'],windows=windows,
                cases=sum(len(r['cases']) for r in windows.values()),pd1_tasks=total,issued_delta=change)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('device',type=Path)
    parser.add_argument('fixtures',type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.device,args.fixtures),indent=2))
