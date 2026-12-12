"""Read-only replay of the historical failed combination. No old executable is loaded."""
import argparse
import csv
from pathlib import Path
import json
import re
import sys
from replay import sha,require,read
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/admission'))
from inspect_kl1 import RETIRED,validate,layout


def review(device):
    root=device/'canary-01'
    work=root/'native'
    trace=work/'xre.csv'
    tq=work/'after/pd1.tqinfo'
    journal=device/'recovery-inspect.log'
    digests={p.name:sha(p.read_bytes()) for p in (trace,tq,journal)}
    require(digests=={'xre.csv':'d867421c360b929fc4ad625bead1f35f573ed2c3e521e978735e4f9fcde32617',
        'pd1.tqinfo':'1c98d06eb048e39fa2b90bac5001261bcbbf3bfcadcb1e162b99da21b62d7785',
        'recovery-inspect.log':'a2ec73adea7e0faf10ca9f2c3ea7fdd3733560aee60a6f3685a7577bd4546187'},'historic records')
    manifest=read(device/'canary-01.json')
    require(RETIRED <= set(manifest['files'].values()),'every retired host tool')
    require(read(root/'summary.json')['safe_to_release'] is False and not (root/'hal/run.json').exists(),'isolation')
    with trace.open(encoding='ascii',newline='') as f:rows=list(csv.DictReader(f))
    a=[(int(r['a']),int(r['b'])) for r in rows if r['op']=='alloc']
    require([n for n,_ in a]==[192,4288,192,2176,256,500,340],'actual unpadded layout')
    require([r['op'] for r in rows[-11:]]==['config','arg','arg','arg','launch']*2+['wait'] and
            all(int(r['rc'])==0 for r in rows[:-1]) and int(rows[-1]['rc'])==-714,'historic wait')
    require(not any(r['op'] in ('free','D2H') for r in rows),'unexpected explicit release or readback')
    raw=tq.read_bytes()
    require(b'tq5: state=HANG #all=1 #running=1' in raw,'queue hang')
    task=re.search(rb'tk=(\d+) .name=k2rt_q2 .addr=(0x\w+) .ksz=(0x\w+)',raw)
    require(task and task[1]==b'29131669' and (int(task[3],16),int(task[2],16))==a[-1],'token and footprint')
    words=[int(x,16) for x in re.findall(rb'param\[\d+\]= (0x\w+)',raw)]
    params=[lo+(hi<<32) for lo,hi in zip(words[::2],words[1::2],strict=True)]
    require(params==[int(r['c']) for r in rows if r['op']=='arg'][3:]==[p+64 for n,p in a[2:5]],'recorded arguments')
    kernel=journal.read_bytes()
    require(sorted(re.findall(rb'cl-(\d+) exception token=29131669 reason=0x2',kernel))==[b'0',b'1',b'2',b'3'] and
            kernel.count(b'reason[1] RD_OVER_IBUF')==4,'kernel event')
    failed=dict(layout('fixed'),order=['x','w1','tmp','w2','y','q1','q2'],slots=[n for n,_ in a])
    try:validate(failed)
    except ValueError:pass
    else:raise ValueError('failed combination incorrectly admitted')
    return dict(evidence=digests,retired_sha256=sorted(RETIRED),rejected_plan=failed,real_attempts_this_round=0,
                historical_wait=-714,error_token=29131669,cluster_reports=4,fault='RD_OVER_IBUF',
                recorded_q2_params=list(map(hex,params)),historical_code_readback=False,cause_proven=False)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('historic_device',type=Path)
    print(json.dumps(review(p.parse_args().historic_device),indent=2))
