"""Verify one logical FC: partition, byte traffic, attribution, numerical outputs and time."""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import struct


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def records(folder, name):
    with (folder / name).open(encoding="ascii", newline="") as stream:
        reader = csv.DictReader(stream)
        require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames), name)
        return [{k: (v if k in ("bdf", "event") else int(v)) for k, v in row.items()}
                for row in reader]


@lru_cache(maxsize=16)
def expected(m, n, k, seed):
    # The final four reduction coordinates distinguish global row/column positions.
    # Store only the digest. Generate each output row independently, without the SDK.
    left = [[((r+3)*(5+t%64)+t%13+7*seed)%25-12 for t in range(k-4)] for r in range(29)]
    weights = [[((c+7)*(11+t%64)+t%17)%23-11 for t in range(k-4)] for c in range(31)]
    base = [[sum(x*w for x,w in zip(row,col)) for col in weights] for row in left]
    bias = [(c%67-33)-2*((c//67)%67-33) for c in range(n)]
    packing = struct.Struct("<" + str(n) + "f")
    h = sha256()
    for r in range(m):
        shift=(r%61-30)-3*((r//61)%61-30)
        row=base[r%29]
        h.update(packing.pack(*(row[c%31]+bias[c]+shift for c in range(n))))
    return h.hexdigest()


def inspect(folder, stage, m, n, k, policy, rounds, external=None):
    folder = Path(folder)
    require(stage in ("audit","single","host","device"),"invalid stage")
    require((stage=="audit" and rounds==0) or (stage=="single" and rounds==1) or
            (stage in ("host","device") and 2<=rounds<=16),"rounds")
    topology=records(folder,"topology.csv")
    require([r["pd"] for r in topology]==[0,1] and len({r["bdf"] for r in topology})==1 and
            all(r["total"]>=r["free"]>=r["largest"]>0 and r["generation"]>0 for r in topology),
            "topology")
    plan=records(folder,"plan.csv")
    require(len(plan) in (1,2) and all(r["count"]==len(plan) and r["ordinal"]==0 and
            r["bdf"]==topology[0]["bdf"] and r["k"]==k for r in plan), "logical device")
    ranks=[r["pd"] for r in plan]
    require(len(set(ranks))==len(ranks) and all(pd in (0,1) for pd in ranks),"physical owners")
    axis=plan[0]["axis"]
    require(all(r["axis"]==axis for r in plan),"inconsistent partition")
    require(axis in (1,2,3) and len(plan)==(1 if axis==1 else 2),"partition rank")
    if policy.startswith("pd"):
        require(axis==1 and ranks==[int(policy[-1])],"pin")
    if policy in ("split_n","split_m"):
        require(axis=={"split_n":2,"split_m":3}[policy],"diagnostic strategy")
    cursor=0
    for r in plan:
        lm,ln=r["m"],r["n"]
        require(lm>0 and ln>0 and r["x_bytes"]==lm*k and r["w_bytes"]==ln*k and r["y_bytes"]==lm*ln*4,
                "operand extents")
        require(r["arena"]>=r["x_bytes"]+r["w_bytes"]+r["y_bytes"] and
                r["arena"]<=topology[r["pd"]]["free"],"owner capacity")
        if axis==2:
            require(r["m0"]==0 and lm==m and r["n0"]==cursor,"N partition")
            cursor+=ln
        else:
            require(r["n0"]==0 and ln==n and r["m0"]==cursor,"M partition")
            cursor+=lm
    require(cursor==(n if axis==2 else m) and sum(r["m"]*r["n"] for r in plan)==m*n,
            "missing or duplicated work")
    calls=records(folder,"calls.csv")
    owners=records(folder,"owners.csv")
    events=[("load",0)]
    if stage=="audit":
        events.append(("audit",0))
    elif stage=="device":
        events+=[("prepare",0)]+[("execute",i) for i in range(rounds)]+[
            ("read",0),("prepare",1),("control",0),("read",1)]
    else:
        events.extend(("run",i) for i in range(rounds))
    require([(v["event"],v["index"]) for v in calls]==events and len(owners)==len(calls)*len(ranks),
            "trace coverage")
    last={pd:0 for pd in ranks}
    identities={}
    compute_spans=[]
    overlaps=[]
    hot_traffic=[]
    guard=256 if stage in ("audit","single") else 0
    expected_op=dict(load=1, run=2, audit=3, prepare=4, execute=5, read=6, control=5)
    for i,call in enumerate(calls):
        key=call["event"]
        compute=key in ("execute","control","run")
        require(call["op"]==expected_op[key] and call["begin"]<=call["internal_begin"]<=
                call["internal_end"]<=call["end"] and call["begin"]<call["end"],"caller timing")
        require(call["ready"]==int(key in ("execute","control","read","run")), "publication state")
        if i: require(calls[i-1]["end"]<=call["begin"],"caller clock")
        group=owners[i*len(ranks):(i+1)*len(ranks)]
        require([r["pd"] for r in group]==ranks,"order")
        for j,r in enumerate(group):
            pd=r["pd"]
            require((r["event"],r["index"])==events[i] and r["status"]==0 and r["sdk"]==0 and
                    r["pid"]>0 and r["generation"]>0 and r["stream"]>0,"owner")
            identity=(r["pid"],r["generation"],r["stream"])
            require(identities.setdefault(pd,identity)==identity,"owner changed")
            require(r["launches"]==last[pd]+int(compute),"physical launch count")
            last[pd]=r["launches"]
            if compute:
                require(call["begin"]<=r["fc0"]<r["fc1"]<=call["end"],"kernel interval")
            else:
                require(r["fc0"]==r["fc1"]==0,"unexpected compute")
            x,w,y=(plan[j][name] for name in ("x_bytes","w_bytes","y_bytes"))
            up=down=0
            if key=="load":
                up=w+32+6*guard
            if key in ("prepare","run","audit"):
                up=x+16+6*guard+(y if guard else 0)
            if key in ("run","read","audit"):
                down=x+w+y+48+12*guard if guard else y
            require((r["h2d"],r["d2h"])==(up,down),"per-operation physical copy bytes")
            require(r["allocs"]==1 and r["capacity"]==plan[j]["arena"] and
                    r["guards"]==(12 if guard and key!="load" else 0),"allocation and guard count")
        if compute and key!="control":
            compute_spans.append(max(r["fc1"] for r in group)-min(r["fc0"] for r in group))
            overlaps.append(max(0,min(r["fc1"] for r in group)-max(r["fc0"] for r in group))
                            if len(group)>1 else 0)
            hot_traffic.append([sum(r[key] for r in group) for key in ("h2d","d2h")])
    require(len({v[0] for v in identities.values()})==len(ranks),"owners shared a process")
    counts=[last.get(pd,0) for pd in (0,1)]
    if external is not None:
        require(counts==external,"physical counters and application disagree")
    outputs={}
    for seed in range(0 if stage=="audit" else 1 if stage=="single" else 2):
        file=folder/f"y{seed}.bin"
        require(file.stat().st_size==m*n*4,"output extent")
        digest=sha256(file.read_bytes()).hexdigest()
        require(digest==expected(m,n,k,seed),"independent FP32 output")
        outputs[str(seed)]=digest
    if stage=="audit": require(not list(folder.glob("y*.bin")),"output on zero-launch path")
    samples=[c for c in calls if c["event"] in ("execute","run")]
    hot=samples[1:]
    timing={}
    if hot:
        span=hot[-1]["end"]-hot[0]["begin"]
        operations=2*m*n*k
        timing=dict(operations_per_request=operations, hot_requests=len(hot),
                    cold_call_ns=samples[0]["end"]-samples[0]["begin"], hot_batch_ns=span,
                    hot_median_ns=median(c["end"]-c["begin"] for c in hot),
                    hot_common_compute_ns=sum(compute_spans[1:]),hot_overlap_ns=sum(overlaps[1:]),
                    hot_h2d_bytes=sum(r[0] for r in hot_traffic[1:]),
                    hot_d2h_bytes=sum(r[1] for r in hot_traffic[1:]),
                    hot_batch_tops=operations*len(hot)/span/1000,
                    hot_kernel_tops=operations*len(hot)/sum(compute_spans[1:])/1000)
    return dict(shape_mnk=[m,n,k],stage=stage,policy=policy,rounds=rounds,axis=axis,plan=plan,
                per_pd_tasks=counts,output_sha256=outputs,timing=timing,
                h2d_bytes=sum(r["h2d"] for r in owners),d2h_bytes=sum(r["d2h"] for r in owners))


def efficiency(single0,single1,automatic):
    cases=[single0,single1,automatic]
    for field in ("shape_mnk","stage","rounds","output_sha256"):
        require(all(c[field]==automatic[field] for c in cases),"unmatched "+field)
    require([c["policy"] for c in cases]==["pd0","pd1","auto"] and
            all(c["timing"] for c in cases),"expected two pinned arms and ordinary automatic arm")
    result=dict(stage=automatic["stage"], shape_mnk=automatic["shape_mnk"],axis=automatic["axis"])
    for key in ("hot_batch_tops","hot_kernel_tops"):
        rates=[c["timing"][key] for c in cases]
        result[key]=dict(pd0=rates[0],pd1=rates[1],auto=rates[2],pct_of_sum=100*rates[2]/sum(rates[:2]),
                         speedup_vs_fastest=rates[2]/max(rates[:2]))
    return result


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("stage")
    ap.add_argument("dims",type=int,nargs=3,metavar="dimension")
    ap.add_argument("policy"); ap.add_argument("rounds",type=int)
    args=ap.parse_args()
    print(json.dumps(inspect(args.folder,args.stage,*args.dims,args.policy,args.rounds),indent=2))
