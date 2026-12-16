# SPDX-License-Identifier: Apache-2.0
"""Check prep intervals against GU enqueue calls using a single steady clock."""
import argparse
import json
from pathlib import Path

def require(ok,what):
    if not ok: raise ValueError(what)

def analyse(lines,arm=None):
    out=[]
    for line in lines:
        if not line.startswith('K52 prep '):continue
        pairs=[v.split('=',1) for v in line.split()[2:]]
        fields=dict(pairs)
        require(len(fields)==len(pairs),'duplicate')
        calls=[tuple(map(int,v.split(','))) for v in fields.pop('spans').split(';')]
        a={name:int(value) for name,value in fields.items()}
        require(a['overlap'] in (0,1) and a['pd'] in (0,1) and a['first']%16==0 and
                1<=a['rows']<=32 and a['next']-a['first'] in (16,32),'binding')
        require(len(calls)==a['launches'] and 1<=len(calls)<=544,'count')
        require(a['issued']==calls[0][1] and calls[-1][1]<=a['submitted']<=a['completed'],'order')
        end=0
        cuts=[]
        for t0,t1 in calls:
            require(end<=t0<=t1,'clock')
            end=t1
            cuts.append(max(0,min(a['end'],t1)-max(a['begin'],t0)))
        require(a['end']>=a['begin']>=a['issued'],'ready')
        require(sum(cuts)==a['intersection_ns'] and sum(x>0 for x in cuts)==a['intersections'],'overlap')
        if a['overlap']==0:require(a['begin']>=a['completed'] and not sum(cuts),'serial')
        out.append(a)
    require(bool(out) and len({a['overlap'] for a in out})==1,'arm')
    active=sum(a['intersection_ns']>0 for a in out)
    if arm is not None:
        require(arm==out[0]['overlap'] and bool(active)==bool(arm),'control')
    return dict(arm=out[0]['overlap'],plans=len(out),with_intersection=active,
                host_plan_bytes=out[0]['bytes'],host_enqueue_intersection_ns=sum(a['intersection_ns'] for a in out),
                host_prepare_ns=sum(a['end']-a['begin'] for a in out))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('log',type=Path)
    p.add_argument('--require-overlap',type=int,choices=[0,1])
    args=p.parse_args()
    print(json.dumps(analyse(args.log.read_text(errors='replace').splitlines(),args.require_overlap)))
