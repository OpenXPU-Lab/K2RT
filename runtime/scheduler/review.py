"""Offline replay of three equal-work runs. Requires the exact staged release."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct


def require(ok, why):
    if not ok:
        raise ValueError(why)


def ratios(a, b, both):
    return dict(efficiency_vs_sum=both/(a+b), efficiency_vs_twice_faster=both/(2*max(a,b)),
                speedup_vs_faster=both/max(a,b))


def check(folder, release):
    s=json.loads((folder/"summary.json").read_bytes())
    events=[json.loads(t) for t in (folder/"events.jsonl").read_bytes().splitlines()]
    begin=events[0]
    require(begin["event"]=="begin" and all(s[k]==v for k,v in begin.items() if k!="event"),"begin")
    mode=s["mode"]
    require(mode in ("single0","single1","dual","smoke0","smoke1"),"compute runs only")
    pds=[0,1] if mode=="dual" else [int(mode[-1])]
    n=s["count"]
    require(0<=s["offset"] and len(pds)<=n and s["offset"]+n<=1797 and s["completed"]==n,"range")
    data=(release/"cases.bin").read_bytes()
    require(sha256(data).hexdigest()==s["dataset"]==
            "4821a3ffc6a0e87f3c838da34824eb2178938a719337a71a7b8cee4314f447b7","dataset")
    names=["libk2rt.so","fleet.py"]+[f"k2rt-sched-{p}" for p in pds]
    require(s["artifacts"]=={k:sha256((release/k).read_bytes()).hexdigest() for k in names},"program")
    require(s["clock"]=="CLOCK_MONOTONIC" and s["transport"]=="host-staged" and
            s["end_ns"]-s["start_ns"]==s["wall_ns"]>0 and
            s["requests_per_second"]==n*1e9/s["wall_ns"],"timing")
    ids={}
    expected={str(p):list(range(s["offset"]+j,s["offset"]+n,len(pds))) for j,p in enumerate(pds)}
    for j,p in enumerate(pds):
        ready=events[1+j]
        ids[p]=ready["pid"]
        require(ready==dict(event="ready",pd=p,pid=ids[p],pci=256,model=0,status=0),"identity")
        require(events[-len(pds)+j]==dict(event="exit",pd=p,pid=ids[p],status=0,extra=""),"exit")
    require(len(set(ids.values()))==len(pds) and events[1+len(pds)]==
            dict(event="plan",assignments=expected),"placement")
    rows=events[2+len(pds):-len(pds)]
    require(len(rows)==n,"result count")
    digest=sha256()
    correct=0
    previous=s["start_ns"]
    for i,row in enumerate(rows):
        pd=pds[i%len(pds)]
        job=s["offset"]+i
        pos=6208+257*job
        sample=data[pos:pos+257]
        values=dict(event="result",job=job,pd=pd,pid=ids[pd],generation=1+i//len(pds),
                    status=0,close_status=0,code_verified=1,guards=1,allocations=7,frees=7,
                    launches=2,stream_waits=1,upload_waits=1,h2d_bytes=8000,d2h_bytes=8128,
                    consumed=1,primary=0,failed=0,channel=0,ambiguous=0,drain_error=0,
                    release_error=0,release_mask=0,allocated_mask=0,uploaded_mask=0,
                    tmp=sample[65:129].hex(),y=sample[129:].hex())
        require(all(row.get(k)==v for k,v in values.items()),f"job {job}")
        if i and i%len(pds)==0:
            previous=max(t["end_ns"] for t in rows[i-len(pds):i])
        require(row["stream"]>0 and previous<=row["start_ns"]<row["end_ns"]<=s["end_ns"],"wave")
        scores=bytes.fromhex(row["y"])
        digest.update(scores)
        correct+=max(range(10),key=struct.unpack("<32i",scores).__getitem__)==sample[64]
    require(s["result_sha256"]==digest.hexdigest() and s["correct"]==correct and
            s["launches"]=={p:2*len(work) for p,work in expected.items()},"summary")
    out={k:s[k] for k in ("mode","offset","count","correct","result_sha256","launches","wall_ns",
                           "requests_per_second","ready_ns","through_exit_ns")}
    if n>2:
        warm=rows[2:]
        span=max(r["end_ns"] for r in warm)-min(r["start_ns"] for r in warm)
        out.update(after_two_count=n-2,after_two_worker_span_ns=span,after_two_rps=(n-2)*1e9/span)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("release",type=Path)
    p.add_argument("runs",type=Path,nargs=3,metavar="RUN_DIR")
    p.add_argument("--source",choices=("cpu-mock","device"),required=True)
    args=p.parse_args()
    runs=[check(d,args.release) for d in args.runs]
    require([s["mode"] for s in runs]==["single0","single1","dual"] and
            len({(s["offset"],s["count"],s["result_sha256"]) for s in runs})==1,"same workload")
    report=dict(source=args.source,runs=runs)
    if args.source=="device":
        report["wall"]=ratios(*(s["requests_per_second"] for s in runs))
        if runs[0]["count"]>2:
            report["after_two_worker_span"]=ratios(*(s["after_two_rps"] for s in runs))
    print(json.dumps(report,indent=2))
