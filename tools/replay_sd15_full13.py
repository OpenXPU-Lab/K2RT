#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay the published SD1.5 full-graph qualification and optional ABBA timeline."""

from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import re
from statistics import median


ROOT=Path(__file__).resolve().parents[1]
COUNTS={'serial':[247920,0],'secondary':[0,123960],'auto':[123960,123960]}
SEEDS={'serial':[(20261109,0),(20261110,0)],'secondary':[(20261110,1)],'auto':[(20261109,0),(20261110,1)]}
FILES=('context.bin','time.bin','schedule.tsv','init_f32.bin',
       *(f'step{i:02d}.bin' for i in range(1,21)),'device-output.bin','k200.png')


def require(condition,message):
    if not condition:
        raise ValueError(message)


def is_sha(value):
    return isinstance(value,str) and re.fullmatch('[0-9a-f]{64}',value) is not None


def measure(case, gold):
    mode=case['policy']
    require(case['tasks']==COUNTS[mode], 'full device task inventory')
    rows=case['requests']
    require([(r['seed'],r['pd']) for r in rows]==SEEDS[mode], 'request placement')
    require(len(case['peak_hbm_pages'])==2, 'two sampled physical domains required')
    for pd,pages in enumerate(case['peak_hbm_pages']):
        require(0 < pages <= 32768 if COUNTS[mode][pd] else pages==0, 'HBM sample inventory')
    require(case['min_available_kib']>=3145728, 'host memory reserve')
    for request in rows:
        require(request['files']==gold[str(request['seed'])], 'reference bytes changed')
        start,png,end=request['request_ns']
        (u0,u1),(v0,v1)=request['unet_ns'],request['vae_ns']
        require(0 <= start <= u0 < u1 < v0 <= v1 <= png <= end <= case['exit_ns'], 'graph and process clocks')
        require(request['unet_arena_bytes']==768<<20 and request['vae_arena_bytes']==512<<20,
                'runtime arena budget')
    if mode=='serial':
        require(rows[0]['request_ns'][2]<=rows[1]['request_ns'][0], 'serial placement overlapped')
    if mode=='auto':
        require(case['concurrent_hbm_samples']>0 and max(r['unet_ns'][0] for r in rows)<min(r['unet_ns'][1] for r in rows),
                'no observed concurrent U-Nets')
    else:
        require(case['concurrent_hbm_samples']==0, 'unexpected use of both domains')
    png_ns=max(r['request_ns'][1] for r in rows)
    return dict(policy=mode,tasks=case['tasks'],png_s=png_ns/1e9,exit_s=case['exit_ns']/1e9,
                images_s=len(rows)*1e9/png_ns,drained_images_s=len(rows)*1e9/case['exit_ns'],
                sites=[dict(seed=r['seed'],pd=r['pd'],launch_to_png_s=(r['request_ns'][1]-r['request_ns'][0])/1e9,
                            enqueue_to_png_s=r['request_ns'][1]/1e9) for r in rows])


def replay(data):
    require(data['schema']==1 and data['prompt']=='a red ceramic mug on a wooden table' and data['negative_prompt']=='' and
            data['dimensions']==[512,512] and data['steps']==20 and data['sampler']=='Euler' and data['cfg']==7.5 and
            data['page_bytes']==131072,'unknown request contract')
    gold=data['reference']
    require(set(gold)=={'20261109','20261110'} and all(set(row)==set(FILES) and all(is_sha(h) for h in row.values())
                                                      for row in gold.values()), 'reference digest inventory')
    require(gold['20261109']['k200.png']!=gold['20261110']['k200.png'], 'independent seeded outputs')
    accepted=[measure(c,gold) for c in data['qualification']]
    require([c['policy'] for c in accepted]==['serial','secondary','auto'], 'qualification protocol')
    result=dict(qualification=accepted)
    if data['abba']:
        abba=[measure(c,gold) for c in data['abba']]
        require([c['policy'] for c in abba]==['serial','auto','auto','serial'], 'ABBA protocol')
        for metric in ('images_s','drained_images_s'):
            a,b,c,d=[row[metric] for row in abba]
            result[metric+'_ratios']=dict(AB=b/a,BA=c/d,median=median((b,c))/median((a,d)))
        result['abba']=abba
    return result


def self_test(data):
    valid=data['qualification'][0]
    gold=data['reference']
    for change in ('tasks','output','timeline','foreign_hbm'):
        case=deepcopy(valid)
        if change=='tasks':
            case['tasks'][0]-=1
        elif change=='output':
            case['requests'][0]['files']['step20.bin']='0'*64
        elif change=='timeline':
            case['requests'][0]['vae_ns'][0]=case['requests'][0]['unet_ns'][0]
        else:
            case['peak_hbm_pages'][1]=1
        try:
            measure(case,gold)
        except ValueError:
            continue
        raise AssertionError('accepted invalid SD1.5 '+change)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('artifact',type=Path,nargs='?',default=ROOT/'docs/research/sd15-full13.json')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    data=json.loads(args.artifact.read_bytes())
    if args.self_test:
        self_test(data)
    print(json.dumps(replay(data),indent=2))
