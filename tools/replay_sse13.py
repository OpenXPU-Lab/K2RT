#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproduce the public SSE and EDMA host-overlap statistics without a device."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.transport.sse13_fixture import prepare_checksum, worker


FLOWS = ("01", "10", "duplex")
PACKETS = (1, 4, 16)
TOTAL = 65536


def require(condition, message):
    if not condition:
        raise ValueError(message)


def quantiles(values):
    ordered = sorted(values)
    return [median(ordered), ordered[(95*len(ordered)+99)//100-1]]


def read_round(row, route, flow, count, index):
    mode, joined, prep, capture, complete, calls = row
    begin, end, cpu = prep
    values = (mode, joined, begin, end, cpu, capture, complete)
    require(all(type(n) is int for n in values), "noninteger round field")
    pds = (0, 1) if flow == "duplex" else (int(flow[0]),)
    require(complete == 4*len(pds), "allocation verification inventory")
    require(mode == int((index%4 in (1,2)) != (flow == '10')), "counterbalanced order")
    require(0 <= begin < end <= capture and 0 < cpu <= end-begin and 0 < joined <= capture,
            "preparation and completion clocks")
    require(end <= joined if mode else joined <= begin, "preparation placement")
    size = TOTAL//count
    expected = {(pd, offset) for pd in pds for offset in range(0,TOTAL,size)}
    require(len(calls) == len(expected) and {(c[0],c[1]) for c in calls} == expected, "copy inventory")
    for lane, offset, start, stop, ticks in calls:
        require(all(type(n) is int for n in (lane,offset,start,stop)) and 0 <= start < stop <= joined,
                "copy clocks")
        require(type(ticks) is int and ticks >= 0 if route == "direct" else ticks is None, "driver acknowledgement")
    for pd in pds:
        lane = sorted((c for c in calls if c[0]==pd),key=lambda c:c[1])
        require(all(a[3] <= b[2] for a,b in zip(lane,lane[1:])), "sync packet order")
    first = min(c[2] for c in calls)
    last = max(c[3] for c in calls)
    return dict(mode=mode, batch=max(joined,end), api=last-first, cpu=cpu,
                overlap=max(0,min(last,end)-max(first,begin)), captures=complete,
                ticks=tuple(c[4] for c in calls if c[4] is not None), calls=len(calls))


def replay(data):
    require(data['schema']==1 and data['bytes_per_direction']==TOTAL and data['prep_bytes']==TOTAL and
            data['prep_checksum']==prepare_checksum(), "unknown fixture")
    source = ROOT / "runtime/transport/latency10.cpp"
    fabric = ROOT / "tensor/kl1_fabric9/fabric.cpp"
    require(data['worker_source_sha256']==sha256(worker(source.read_text(encoding="utf-8")).encode()).hexdigest()
            and data['fabric_source_sha256']==sha256(fabric.read_bytes()).hexdigest(), "fixture source drift")
    reports = {}
    for window in data['windows']:
        route = window['route']
        require(route in ('edma','direct') and route not in reports and window['direct_restored'] is True and
                window['compute_queue_delta']==[0,0], "window admission or retirement")
        require(window['log_method'] in ('byte-overlap','kmsg-sequence') and
                (route!='direct' or window['log_method']=='kmsg-sequence'), "direct ordered-log evidence")
        expected = [(FLOWS[(block+fi)%3],PACKETS[(block+pi)%3],block)
                    for block in range(3) for fi in range(3) for pi in range(3)]
        cases = window['cases']
        require(len(cases)==len(expected), "case inventory")
        samples = defaultdict(list)
        paired = defaultdict(list)
        all_rounds = []
        for case, (flow,count,block) in zip(cases,expected,strict=True):
            require((case['flow'],case['packets'],case['block'])==(flow,count,block) and len(case['rounds'])==8,
                    "case order or round inventory")
            rounds = [read_round(r,route,flow,count,i) for i,r in enumerate(case['rounds'])]
            all_rounds.extend(rounds)
            warm = rounds[4:]
            for row in warm:
                samples[(flow,count,row['mode'])].append(row)
            for a,b in ((warm[0],warm[1]),(warm[2],warm[3])):
                control, overlap = sorted((a,b),key=lambda row:row['mode'])
                order = 'AB' if a is control else 'BA'
                paired[(flow,count,order)].append((control['batch']-overlap['batch'])/control['batch']*100)
        stats = []
        for flow in FLOWS:
            for count in PACKETS:
                arms = {label:samples[(flow,count,i)] for i,label in enumerate(('serial','overlap'))}
                require(all(len(v)==6 for v in arms.values()), "six observations per arm and shape required")
                row = dict(flow=flow,packets=count,samples_per_arm=6)
                for key, label in (('batch','copy_and_prep_ns'),('api','api_shared_ns'),
                                   ('overlap','prepare_inside_api_ns'),('cpu','preparation_cpu_ns')):
                    row[label]={arm:quantiles([r[key] for r in values]) for arm,values in arms.items()}
                if route=='direct':
                    row['per_call_host_poll_ticks']={arm:quantiles([tick for r in values for tick in r['ticks']])
                                                     for arm,values in arms.items()}
                row['paired_median_percent']={order:median(paired[(flow,count,order)]) for order in ('AB','BA')}
                stats.append(row)
        reports[route]=dict(cases=len(cases),rounds=len(all_rounds),calls=sum(r['calls'] for r in all_rounds),
                            acks=sum(len(r['ticks']) for r in all_rounds),
                            verified_allocations=sum(r['captures'] for r in all_rounds),stats=stats)
    require(tuple(reports) in (('edma',),('edma','direct')), "EDMA control and optional Direct comparison required")
    return reports


def self_test():
    valid = [1, 100, [10, 85, 60], 120, 4, [[0, 0, 22, 98, 15]]]
    require(read_round(valid,'direct','01',1,1)['overlap']==63, "positive overlap control")
    bad = (
        [1,100,[10,85,60],120,4,[[0,0,22,98,None]]],
        [1,100,[10,85,60],120,3,[[0,0,22,98,15]]],
        [0,100,[10,85,60],120,4,[[0,0,22,98,15]]],
        [1,100,[10,85,60],120,4,[[0,4096,22,98,15]]],
    )
    for row in bad:
        try:
            read_round(row,'direct','01',1,1)
        except ValueError:
            continue
        raise AssertionError('accepted a malformed overlap sample')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path,nargs='?',default=ROOT/'docs/research/sse13-overlap.json')
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:
        self_test()
    print(json.dumps(replay(json.loads(args.data.read_bytes())),indent=2))
