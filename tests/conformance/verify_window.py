"""Replay a captured device run offline, independently of deployment and the SDK."""
import os
import argparse
import csv
import json
from pathlib import Path
import statistics
import struct

from replay import check_delta, check_state, fixture, issued, read, require, sha, trace, INPUTS


def same_host(frame, pre, idle=True):
    for k in ('hostname','boot_id','kernel','host_arch','driver_srcversion','services','p2p_stub'):
        require(frame[k]==pre[k], 'environment changed: '+k)
    require(frame['p2p_stub']=='0' and not frame['services']['8080']['listeners'], 'P2P or service')
    require(all(frame['services'][p]['http']['status']==200 for p in ('8188','8765')), 'HTTP response')
    require(not idle or not frame['compute_holders'], 'unreleased process')
    for pd in ('0','1'):
        device = frame['devices'][pd]
        require(device['state']=='RUNNING' and device['error']=='no error' and device['resets']==0,
                'PD health')
        require(0 < min(device['temperatures_c']) <= max(device['temperatures_c']) <= 46, 'temperature')
        require(device['page_bytes']>0 and device['total_pages']>0, 'memory telemetry')
        require(not idle or (device['hbm_pages']==0 and not device['sessions']), 'unreleased memory or sessions')


def frame(path, pre, idle=True):
    data = read(path/'snapshot.json')
    same_host(data, pre, idle=idle)
    for pd in ('0','1'):
        raw = (path/f'pd{pd}.tqinfo').read_bytes()
        dev = data['devices'][pd]
        require(sha(raw)==dev['tqinfo_sha256'] and issued(raw, idle=idle)==dev['issued_by_queue'], 'raw counter mismatch')
    return data


def delta(a,b):
    return {p:[y-x for x,y in zip(a['devices'][p]['issued_by_queue'], b['devices'][p]['issued_by_queue'],strict=True)]
            for p in ('0','1')}


def timing(path,n):
    with path.open(encoding='ascii',newline='') as fp:
        rows = list(csv.DictReader(fp))
    require(len(rows)==n,'sample count')
    samples=[]
    for i,row in enumerate(rows):
        require(row['kind']==('hot' if i else 'cold') and int(row['sample'])==i, 'sample sequence')
        require([int(row[k]) for k in ('launches','waits','h2d_bytes','d2h_bytes')]==[2,1,0,128], 'sample counters')
        item={k:int(row[k]) for k in ('submit_ns','wait_ns','run_ns','d2h_ns','wall_ns')}
        item['other_run_ns']=item['run_ns']-item['submit_ns']-item['wait_ns']
        require(min(item.values())>=0 and item['run_ns']>0 and item['wall_ns']>=item['run_ns']+item['d2h_ns'],'timing containment')
        samples.append(item)
    return samples


def verify(root, fixtures, name):
    pre = read(root/(name+'-before.json'))
    require(pre['status']=='ready','preflight')
    same_host(pre, pre)
    manifest = read(root/(name+'.json'))
    base = root/name
    summary = read(base/'summary.json')
    require(summary['status']=='pass' and summary['safe_to_release'] is True and summary['run_id']==manifest['run_id']==name,
            'release or window identity')
    require(summary['manifest']['sha256']==sha((root/(name+'.json')).read_bytes()), 'manifest SHA')
    require(summary['locks']==pre['shared_locks']==manifest['shared_locks'] and len(summary['locks'])==2,'locks')
    require(manifest['runtime_files']==[p for p in pre['sdk'] if p['path'].endswith('/libxpurt.so')], 'SDK identity')
    remote = summary['manifest']['path'].rsplit('/',1)[0]
    require({i['path']:i['sha256'] for i in summary['files']}==
            {remote+'/'+k:v for k,v in manifest['files'].items()}, 'executed file identities')
    begin = current = frame(base/'before',pre)
    outputs = {}
    total = 0
    expected_cases = {'canary':[('native',0,1,True),('hal',0,1,True)],
                      'holdout':[(r,i,1,False) for i in range(8) for r in ('native','hal')],
                      'paired':[(r,0,9,False) for r in ('native','hal','hal','native')]}
    kind = name.split('-')[0]
    for spec, recorded, expected in zip(manifest['cases'],summary['cases'],expected_cases[kind],strict=True):
        label,route,n = spec['label'],spec['route'],spec['n']
        require((route,spec['sample'],n,spec['trace'])==expected, 'case order or route')
        work = base/label
        record = read(work/'run.json')
        require(record==recorded and record['returncode']==0 and not record.get('watchdog'), 'process completion')
        require(record['argv']==[remote+'/'+spec['argv'][0],*spec['argv'][1:]],'actual command')
        require(record['argv'][0].endswith('/k2rt-trace' if spec['trace'] else '/k2rt-kl1') and
                record['argv'][1:]==[route, remote+f"/fixture/test-{spec['sample']:04}",'.',str(n)],'CLI contract')
        require('LD_PRELOAD' not in record['env'] and record['env']['LD_LIBRARY_PATH']==(os.environ["K2RT_SDK_ROOT"] + '/xre/so:' + os.environ["K2RT_SDK_ROOT"] + '/xdnn/so'), 'SDK loader path')
        a = frame(work/'before',pre)
        check_delta(delta(current,a),0)
        drains=[work/'after',*sorted(work.glob('drain-*'))]
        for path in drains[:-1]:
            frame(path,pre,idle=False)
        current = frame(drains[-1],pre)
        change = delta(a,current)
        require(change==record['task_issued_delta'] and spec['expected_pd1_tasks']==2*n, 'case task count')
        check_delta(change,2*n)
        total+=2*n
        source = fixtures/f"test-{spec['sample']:04}"
        for k in INPUTS:
            require(sha((source/(k+'.bin')).read_bytes())==manifest['files'][f'fixture/{source.name}/{k}.bin'], 'fixture SHA')
        tmp,y=fixture(source)
        blobs = {'tmp.bin':tmp,'y.bin':y,**{f'sample-{i:03}.bin':y for i in range(n)}}
        require({k:sha(v) for k,v in blobs.items()}==spec['readbacks'],'independent expected readbacks')
        require({f.name for f in work.glob('*.bin')}==set(blobs),'missing or extra raw file')
        for key,value in blobs.items():
            require((work/key).read_bytes()==value,label+' differs at '+key)
        state = read(work/'state.json')
        check_state(state,route,n)
        if route=='hal':
            line=f'KL1_HAL allocations=5 releases=5 matched=2 dispatch_records=2 barriers=1 queues={n} launches={2*n} waits={n} sdk_error=0'
            require((work/'stderr.log').read_bytes().splitlines().count(line.encode())==1,'HAL queue evidence')
        result = {'index':spec['sample'],'route':route,'pd1_tasks':2*n,'tmp_sha256':sha(tmp),'y_sha256':sha(y),
                  'prediction':max(range(10), key=struct.unpack('<32i', y).__getitem__)}
        require(spec['trace']==(work/'xre.csv').is_file(), 'diagnostic boundary')
        if spec['trace']:
            result['trace'] = trace(work/'xre.csv',n)
        samples = timing(work/'timing.csv',n)
        if n>1:
            result.update(samples=samples, hot_median_ns={k:statistics.median(row[k] for row in samples[1:]) for k in samples[0]})
        require(label not in outputs,'duplicate case')
        outputs[label]=result
    end = frame(base/'after',pre)
    check_delta(delta(current,end),0)
    change = delta(begin,end)
    check_delta(change,total)
    require(change==summary['device_delta'],'window totals')
    report = {'run_id':name,'status':'pass','device_delta':change,'tasks':total,'cases':outputs}
    if kind=='paired':
        report['paired']={}
        for order in ('ab','ba'):
            first,second = [outputs[order+'-'+r]['samples'] for r in ('native','hal')]
            report['paired'][order]={'hal_minus_native_hot_median_ns':{
                k:statistics.median(b[k]-a[k] for a,b in zip(first[1:],second[1:],strict=True)) for k in first[0]}}
    if kind=='holdout':
        require(len({r['tmp_sha256'] for r in outputs.values()})==len({r['y_sha256'] for r in outputs.values()})==8, 'insensitive fixture')
        labels = read(fixtures/'training.json')['device_subset_index_label_pred']
        for i,label,pred in labels:
            matches=[r for r in outputs.values() if r['index']==i]
            require(len(matches)==2 and all(r['prediction']==pred for r in matches), 'classification')
        report['correct_per_route']=sum(label==pred for i,label,pred in labels)
        report['samples_per_route']=len(labels)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('evidence',type=Path)
    p.add_argument('fixtures',type=Path)
    p.add_argument('run')
    a=p.parse_args()
    print(json.dumps(verify(a.evidence,a.fixtures,a.run),indent=2))
