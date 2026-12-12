#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute constant-payload packet counts, API percentiles and host polling ticks."""
from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
from statistics import median
import sys

if __package__:
    from .replay_sse11 import FLOWS, PUBLIC_SOURCES, digest, expected_calls, require
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from replay_sse11 import FLOWS, PUBLIC_SOURCES, digest, expected_calls, require


DATA = Path(__file__).resolve().parents[1]/"docs/research/latency12.json"
PACKETS = (1,4,16)
FLOW_ORDER = tuple(FLOWS)


def sha(value):
    return isinstance(value,str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def inventory(phase):
    if phase == "smoke":
        return [(0,flow,n,3) for flow,n in zip(FLOW_ORDER,PACKETS,strict=True)]
    require(phase in ("edma","direct"),"unknown packet study phase")
    return [(b,FLOW_ORDER[(b+f)%3],PACKETS[(b+j)%3],8) for b in range(3) for f in range(3) for j in range(3)]


def stats(values):
    if not values:
        return None
    ordered = sorted(values)
    index = (95*len(ordered)+99)//100-1
    return dict(n=len(ordered),p50=median(ordered),p95=ordered[index],minimum=ordered[0],maximum=ordered[-1])


def round_check(batch,flow,total,packet,route):
    slots = expected_calls(flow,total,packet)
    join,capture = (batch[key] for key in ("join_ns","capture_ns"))
    require(type(join) is int and type(capture) is int and 0 < join < capture and
            batch["captures"] == 4*len(FLOWS[flow]),"batch clocks or independent byte verification")
    left,right,combined = None,None,{}
    individual,tick = [],[]
    for call,(pd,offset) in zip(batch["calls"],slots,strict=True):
        lane,off,start,end,ticks = call
        require((lane,off) == (pd,offset) and all(type(x) is int for x in (lane,off,start,end)) and
                combined.get(lane,0) <= start < end <= join,"packet identity, order or call clock")
        require((type(ticks) is int and ticks >= 0) if route == "direct" else ticks is None,
                "SSE completion evidence does not match route")
        left = min(start,left) if left is not None else start
        right = max(end,right) if right is not None else end
        combined[lane] = end
        individual.append(end-start)
        if ticks is not None:
            tick.append(ticks)
    return dict(api_ns=right-left,join_ns=join,capture_ns=capture,call_ns=individual,host_poll_ticks=tick)


def replay(doc):
    require((doc["schema"],doc["scope"],doc["tier"]) == (1,"same-total-owned-hbm-packets","HBM") and
            set(doc["source_sha256"]) == set(PUBLIC_SOURCES) and all(map(sha,doc["source_sha256"].values())),
            "study or source identity")
    keys,summary,arms = set(),{},defaultdict(dict)
    for window in doc["windows"]:
        phase,total = window["phase"],window["total_bytes"]
        route = "direct" if phase == "direct" else "edma"
        require(total in (65536,131072) and (phase,total) not in keys and window["direct_restored"] is True and
                window["compute_queue_delta"] == [0,0],"window extent or restoration")
        keys.add((phase,total))
        buckets = defaultdict(list)
        totals = dict(cases=0,rounds=0,api_calls=0,acknowledged=0,captures=0)
        for case,(block,flow,count,repeats) in zip(window["cases"],inventory(phase),strict=True):
            require((case["block"],case["flow"],case["packets"],case["route"]) == (block,flow,count,route) and
                    case["packet_bytes"]*count == total and case["released_regions"] == 2*len(FLOWS[flow]) and
                    len(case["rounds"]) == repeats,"packet counts, order or retirement")
            rows = [round_check(r,flow,total,total//count,route) for r in case["rounds"]]
            buckets[flow,count].append(rows)
            totals["cases"] += 1
            totals["rounds"] += repeats
            totals["api_calls"] += count*len(FLOWS[flow])*repeats
            totals["acknowledged"] += sum(len(r["host_poll_ticks"]) for r in rows)
            totals["captures"] += 4*len(FLOWS[flow])*repeats
        for (flow,count),blocks in buckets.items():
            combined = [r for samples in blocks for r in samples[1:]]
            result = {k:stats([r[k] for r in combined]) for k in ("api_ns","join_ns","capture_ns")}
            result.update({k:stats([v for r in combined for v in r[k]]) for k in ("call_ns","host_poll_ticks")})
            result["initial_api_ns"] = stats([r[0]["api_ns"] for r in blocks])
            result["bytes_per_round"] = total*len(FLOWS[flow])
            summary[f'{phase}-{total//1024}-{flow}-p{count}'] = result
            if phase != "smoke":
                arms[route,total,flow][count] = result["api_ns"]
        summary[f'{phase}-{total//1024}-inventory'] = totals
    require(keys,"no qualified windows supplied")
    comparisons = {}
    for (route,total,flow),values in arms.items():
        coalesced = values[1]
        ratios = {
            f"{count}_vs_1":{f"{metric}_ratio":values[count][metric]/coalesced[metric] for metric in ("p50","p95")}
            for count in (4,16)
        }
        comparisons[f"{route}-{total//1024}-{flow}"] = dict(ratios,
            one_wins_both_percentiles=all(r > 1 for fields in ratios.values() for r in fields.values()))
    return dict(measurements=summary,same_route_coalescing=comparisons)


def self_test():
    require(stats(list(range(1,22)))["p95"] == 20 and stats([3,1])["p50"] == 2,"percentile convention")
    windows = []
    for phase in ("edma","direct"):
        cases = []
        for block,flow,count,rounds in inventory(phase):
            total = 65536
            packet = total//count
            calls = [[pd,offset,offset//packet*10+2,offset//packet*10+8,41 if phase == "direct" else None]
                     for pd,offset in expected_calls(flow,total,packet)]
            end = 10*count
            cases.append(dict(block=block,flow=flow,packets=count,route=phase,packet_bytes=packet,
                              released_regions=2*len(FLOWS[flow]),rounds=[dict(join_ns=end,capture_ns=end+500,
                              calls=calls,captures=4*len(FLOWS[flow])) for _ in range(rounds)]))
        windows.append(dict(phase=phase,total_bytes=65536,direct_restored=True,compute_queue_delta=[0,0],cases=cases))
    doc = dict(schema=1,scope="same-total-owned-hbm-packets",tier="HBM",windows=windows,
               source_sha256={name:"0"*64 for name in PUBLIC_SOURCES})
    checked = replay(doc)
    measure = checked["measurements"]["direct-64-duplex-p16"]
    require(measure["api_ns"]["n"] == 21 and measure["host_poll_ticks"]["n"] == 672 and
            checked["measurements"]["edma-64-duplex-p16"]["host_poll_ticks"] is None,"synthetic replay controls")
    for event,field,value in ((0,"calls",[[0,0,2,8,10]]),(1,"calls",[[0,0,2,8,None]]),(0,"join_ns",0),
                              (0,"capture_ns",1),(0,"captures",3)):
        wrong = deepcopy(doc)
        wrong["windows"][event]["cases"][0]["rounds"][0][field] = value
        try:
            replay(wrong)
        except ValueError:
            continue
        raise ValueError("replay accepted altered " + field)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--table",action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("PASS latency12 replay controls", file=sys.stderr)
    if args.self_test and not args.table and not args.data.is_file():
        return
    raw = args.data.read_bytes()
    report = replay(json.loads(raw))
    if args.table:
        print("| Route, total, flow, packets | API p50/p95 us | Dispatch p50/p95 us | Poll ticks p50/p95 |")
        print("|---|---:|---:|---:|")
        for key,row in report["measurements"].items():
            if key.endswith("-inventory"):
                continue
            a,d,p = row["api_ns"], row["join_ns"], row["host_poll_ticks"]
            ticks = f"{p['p50']:.1f} / {p['p95']}" if p else "unobserved"
            print(f"| {key} | {a['p50']/1000:.3f} / {a['p95']/1000:.3f} | {d['p50']/1000:.3f} / {d['p95']/1000:.3f} | {ticks} |")
    else:
        print(json.dumps(dict(data_sha256=digest(raw),**report),indent=2))


if __name__ == "__main__":
    main()
