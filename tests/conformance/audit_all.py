"""Local replay of merged driver, runtime, fixture and service evidence. No SDK or SSH."""
import os
import argparse
import csv
import json
import re
import struct
from pathlib import Path
from replay import read, require, fixture, sha, check_state, trace, check_trace, check_delta, issued, INPUTS
from verify_window import delta, frame, same_host, verify
from rejection import verify_rejection, VERSIONS

WINDOWS={'audit-02':0,'storage-02':0,'single-02':2,'control-02':8,'holdout-02':32,
         'paired-02':72,'onnx-02':16,'sine-02':36,'ort-02':4}
RECOVERY={'rejectfirst-02':0,'rejectsecond-02':2}
HAL='KL1_HAL allocations=5 releases=5 matched=2 dispatch_records=2 barriers=1 queues=1 launches=2 waits=1 sdk_error=0'


def calls(path):
    ops=[]
    last=0
    with path.open(encoding='ascii',newline='') as f:
        for r in csv.DictReader(f):
            require(last<=int(r['start_ns'])<=int(r['end_ns']) and int(r['rc'])==0,'trace status')
            last=int(r['end_ns'])
            ops.append((r['op'],*[int(r[k]) for k in 'abc']))
    return ops


def storage(events):
    require(events[0][:2]==('device',1) and events[1][0]=='create' and events[1][1]>0 and
            events[-1][:2]==('destroy',events[1][1]),'PyTorch owner')
    live={}
    totals={'H2D':[],'D2H':[],'alloc':[],'free':[],'wait':[]}
    for op,a,b,c in events[2:-1]:
        require(op in totals,'compute or unexpected transfer in storage test')
        if op=='alloc':
            require(b>0 and b not in live,'allocation ownership')
            live[b]=a
        elif op=='free':
            require(a in live,'release without allocation')
            del live[a]
        elif op=='wait':
            require(a==0,'wrong transfer stream')
        else:
            require(live.get(b)==a,'copy bounds')
        totals[op].append(a)
    require(not live and totals['H2D']==totals['D2H']==[64,256,256] and len(totals['wait'])==3 and
            len(totals['alloc'])==len(totals['free'])==7 and totals['alloc'][-1]==17,'storage contract')
    return dict(H2D_bytes=sum(totals['H2D']),D2H_bytes=sum(totals['D2H']),allocations=7,frees=7,launches=0)


def inspect_case(device, fixtures, name, spec, work):
    kind=name.split('-')[0]
    label=spec['label']
    output=(work/'stdout.log').read_text()
    errors=(work/'stderr.log').read_text()
    require(('XPURT ' + os.environ["K2RT_SDK_ROOT"] + '/xre/so/libxpurt.so.1 loaded') in errors, 'loaded SDK')
    if name in RECOVERY:
        phase=kind.removeprefix('reject')
        require(spec['argv']==['setter-release-01/k2rt-setter',label,phase] and
                spec['expected_pd1_tasks']==RECOVERY[name]//2,'bound refusal')
        return verify_rejection(work,label,phase)
    result={}
    for f,h in spec['readbacks'].items():
        require(sha((work/f).read_bytes())==h,'manifest readback '+f)
    if kind in ('audit','single','control','holdout','paired'):
        route,n=spec['route'],spec['n']
        audit=kind in ('audit','single')
        check_state(read(work/'state.json'),route,n,audit)
        require(spec['expected_pd1_tasks']==2*n,'dispatch count')
        if spec['trace']:
            result=trace(work/'xre.csv',n,audit)
        if kind in ('audit','single','control'):
            for stage,payload,extent in [(0,500,512),(1,340,384)]:
                if audit:
                    require(f'payload={payload} extent={extent} readback=pass' in errors and
                            f'bytes={extent} pc=0 words=6 hash=0 on_xpu=1' in errors,'registration flags')
            folder=device/'fixture'/spec['fixture']
            if n:
                tmp,y=fixture(folder)
                require(tmp==(work/'tmp.bin').read_bytes() and y==(work/'y.bin').read_bytes()==(work/'sample-000.bin').read_bytes(), 'independent controls')
            else:
                require('audit_only=1 code_verified=1 launches=0 frees=7' in output and not list(work.glob('*.bin')),'zero dispatch')
    if kind=='storage':
        require('3 typed round trips, cross-thread delete and explicit rejection passed' in output,'storage behavior')
        result=storage(calls(work/'xre.csv'))
    if kind=='onnx':
        values=struct.unpack('<8i',(work/'output.bin').read_bytes())
        require(values==(-38,-83,-44,-98,-50,-113,-56,-128) and f'route={label}' in output and 'graphs=4 words=8 exact=1' in output,'upstream MatMulInteger')
        require(errors.count(HAL)==(4 if label=='hal' else 0),'ONNX HAL records')
        result['output']=values
    if kind=='sine':
        x=int(spec['argv'][2])
        model=(device.parent/'third_party_model/reference.bin').read_bytes()
        data=(work/'y.bin').read_bytes()
        require(x in [-128,0,127] and len(model)==33*256 and data==model[(x+128)*33:(x+129)*33] and
                'inputs=1 matmul_integer=3 cpu_requantize=3 output_bytes=33' in output,'TFLite per-layer reference')
        require(errors.count(HAL)==(3 if label.startswith('hal') else 0),'TFLite HAL records')
        ops=calls(work/'xre.csv')
        require(len(ops)==132,'three complete graph traces')
        graphs=[check_trace(ops[i:i+44],1,False) for i in range(0,132,44)]
        result=dict(input=x,output=struct.unpack('b',data[-1:])[0],matched_layer_bytes=[16,16,1],
                    launches=sum(g['calls_to_launch'] for g in graphs),matched_frees=sum(g['matched_frees'] for g in graphs))
    if kind=='ort':
        require(errors.count(HAL)==1,'one HAL call')
        y=fixture(fixtures/'test-0000')[1]
        rows=read(work/'reports/results.json')
        require([r['route'] for r in rows]==['native','hal'],'ORT order')
        for row in rows:
            fn=row['route']+'-0000.bin'
            require((work/'reports'/fn).read_bytes()==(work/fn).read_bytes()==y and row['sha256']==sha(y)
                    and row['fixture']==row['reference_class']==row['predicted_class']==0 and row['elapsed_ns']>0,'ORT independent predictions')
        result['session_run_ns']={row['route']:row['elapsed_ns'] for row in rows}
    return result


def audit(device,fixtures,recovery=False):
    anchor=read(device/'recovered.json')
    current=anchor
    windows={}
    selected=WINDOWS|RECOVERY if recovery else WINDOWS
    for name,expected in selected.items():
        pre=read(device/(name+'-before.json'))
        final=read(device/(name+'-after.json'))
        manifest=read(device/(name+'.json'))
        base=device/name
        summary=read(base/'summary.json')
        require(summary['status']=='pass' and summary['safe_to_release'] is True and name==manifest['run_id']==summary['run_id'],'stage status')
        require(summary['manifest']['sha256']==sha((device/(name+'.json')).read_bytes()),'manifest SHA')
        root=summary['manifest']['path'].rsplit('/',1)[0]
        require({r['path']:r['sha256'] for r in summary['files']}=={root+'/'+k:v for k,v in manifest['files'].items()},'staged files')
        if name in RECOVERY:
            require(all(manifest['files']['setter-release-01/'+f]==v for f,v in VERSIONS.items()),'setter binaries')
            require([s['label'] for s in manifest['cases']]==['native','hal'],'both routes')
        require(anchor['shared_locks']==summary['locks']==manifest['shared_locks'] and len(summary['locks'])==2,'dual locks')
        require(anchor['sdk']==pre['sdk']==final['sdk'] and pre['shared_locks']==final['shared_locks']==anchor['shared_locks'],'freshly obtained identities')
        for f in (pre,final):
            same_host(f,anchor)
            require(f['status']=='ready','pre/post health')
        check_delta(delta(current,pre),0)
        current=first=frame(base/'before',anchor)
        check_delta(delta(pre,current),0)
        results={}
        for case,record in zip(manifest['cases'],summary['cases'],strict=True):
            folder=base/case['label']
            require(record==read(folder/'run.json') and record['returncode']==0 and not record.get('watchdog'),'observed exit')
            require(record['argv']==[root+'/'+case['argv'][0],*case['argv'][1:]] and case['argv'][0] in manifest['files'],'executed binary')
            before=frame(folder/'before',anchor)
            check_delta(delta(current,before),0)
            post=[folder/'after',*sorted(folder.glob('drain-*'))]
            for p in post[:-1]:
                frame(p,anchor,idle=False)
            current=frame(post[-1],anchor)
            observed=delta(before,current)
            check_delta(observed,case['expected_pd1_tasks'])
            require(observed==record['task_issued_delta'],'raw per-case counters')
            results[case['label']]=inspect_case(device,fixtures,name,case,folder)
        last=frame(base/'after',anchor)
        check_delta(delta(current,last),0)
        check_delta(delta(last,final),0)
        change=delta(first,last)
        require(change==summary['device_delta'],'window counters')
        check_delta(change,expected)
        if name in ('holdout-02','paired-02'):
            require(verify(device,fixtures,name)==read(device/(name+'-verified.json')),'derived summary')
        if name in RECOVERY:
            require(results==read(device/(name+'-verified.json')),'rejection summary')
        windows[name]=dict(pd1_tasks=expected,cases=results)
        current=final
    total=sum(selected.values())
    change=delta(anchor,current)
    check_delta(change,total)
    return dict(boot_id=anchor['boot_id'],status='pass',post_recovery_pd1_tasks=total,issued_delta=change,
                terminal=current['time'],windows=windows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('device',type=Path)
    p.add_argument('fixtures',type=Path)
    p.add_argument('--recovery',action='store_true',help='include both bounded setter-refusal windows')
    args=p.parse_args()
    print(json.dumps(audit(args.device,args.fixtures,args.recovery),indent=2))
