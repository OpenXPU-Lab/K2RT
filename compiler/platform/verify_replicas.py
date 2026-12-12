"""Recompute request ownership, transport, full outputs and warm batch throughput."""
from array import array
from hashlib import sha256
from pathlib import Path
from statistics import median
import json
import math
import sys

N=32
VALUES=32*896

def require(ok, reason):
    if not ok:raise ValueError(reason)

def floats(path):
    data=array("f")
    with path.open("rb") as src:data.frombytes(src.read())
    if sys.byteorder!="little":data.byteswap()
    require(len(data)==VALUES and all(map(math.isfinite,data)),"invalid F32 payload")
    return data

def verify(out):
    log=json.loads((out/"replicas.json").read_bytes())
    require(sha256((out/"plan.json").read_bytes()).hexdigest()==
            "78a2e7f82dc88015339ed7c913aa4c95c40a36e32598250ffc868f3bd381bbe9","export identity")
    source=log["profile"]["input"]
    require(len(set(source))==8 and
            source==[sha256((out/f"x{i}.f32").read_bytes()).hexdigest() for i in range(8)],"inputs")
    refs=[floats(out/f"ref{i}.f32") for i in range(8)]
    arms=[]
    for index,arm in enumerate(log["arms"]):
        domains=arm["domains"]
        require(domains==([0] if index in (0,3) else [0,1]),"ABBA")
        batch=arm["batch"];req=batch["requests"]
        require([r["index"] for r in req]==list(range(N)) and
                all(r["pd"] in domains for r in req),"request loss")
        active_pids=set();counts=[];overlap_ns=0;max_abs=0
        times={}
        for lane,pd in enumerate(domains):
            lo,hi=(arm[k][lane]["pd"][pd] for k in ("before","after"))
            require(lo["pid"] and lo["pid"]==hi["pid"] and lo["generation"]==hi["generation"] and
                    lo["pid"] not in active_pids,"worker owner")
            active_pids.add(lo["pid"])
            rows=[r for r in req if r["pd"]==pd];counts.append(len(rows));times[pd]=[]
            for r in rows:
                require(batch["begin_ns"]<=r["begin"]<=r["graph_begin"]<=r["graph_end"]<=r["end"]<=batch["end_ns"],
                        "request time")
                times[pd].append((r["graph_begin"],r["graph_end"]))
            require(rows and all(a["end"]<=b["begin"] for a,b in zip(rows,rows[1:])),"overwritten live request")
            for name,per in (("h2d_bytes",VALUES*4),("d2h_bytes",VALUES*4),("launches",5),("waits",1)):
                require(hi[name]-lo[name]==len(rows)*per,name)
            require(arm["loaded"][lane]["pd"][pd]["h2d_bytes"]==52297728,"weight residency")
        if len(domains)==2:
            overlap_ns=sum(max(0,min(b,d)-max(a,c)) for a,b in times[0] for c,d in times[1])
        for i,r in enumerate(req):
            got=floats(out/f"a{index}r{i}.f32")
            for value,ref in zip(got,refs[i%8]):
                err=abs(value-ref);max_abs=max(err,max_abs)
                require(err<=1e-4+1e-4*abs(ref),"output value")
        require(max_abs==arm["max_abs"],"reported error")
        wall=batch["end_ns"]-batch["begin_ns"]
        arms.append(dict(domains=domains,completed=counts,wall_ms=wall/1e6,
                         requests_s=N*1e9/wall,max_abs=max_abs,host_graph_interval_overlap_ms=overlap_ns/1e6))
    require(len(arms)==4,"truncated experiment")
    ratio=median(a["requests_s"] for a in arms if len(a["domains"])==2)/median(
        a["requests_s"] for a in arms if len(a["domains"])==1)
    return dict(backend=log["backend"],logical_devices=1,shape=[32,896],arms=arms,dual_over_single=ratio)

if __name__=="__main__":
    print(json.dumps(verify(Path(sys.argv[1])),indent=2))
