"""Reduce independently verified fleet receipts to like-for-like acceptance rows."""
from argparse import ArgumentParser
import json
from pathlib import Path


def matrix(root):
    def receipt(name):
        read=json.loads((root/(name+"-verified.json")).read_bytes())
        if read["run"]!=name: raise ValueError("run identity")
        return read["cases"]
    def two_orders(names,extract):
        values=[]
        for name in names:
            cases=receipt(name)
            if len(cases)!=3: raise ValueError("two single arms and one dual arm required")
            paired=[case for case in cases.values() if all(i>0 for i in case["issued"])]
            if len(paired)!=1: raise ValueError("one attributed dual arm required")
            values.append(extract(paired[0]))
        return values
    rows=[]
    def bound(key,vals,unit,floor,stretch,scope,lower=False):
        if not vals or any(v<=0 for v in vals): raise ValueError(key)
        v=(max if lower else min)(vals)
        passes=lambda threshold: v<=threshold if lower else v>=threshold
        rows.append(dict(metric=key,values=vals,units=unit,minimum_target=floor,stretch_target=stretch,
                         scope=scope,meets_target=passes(floor),meets_stretch=passes(stretch)))

    fc=receipt("fc4-large-01")
    bound("int8_single", [fc[k]["hot_tops"] for k in ("pd0","pd1")],"TOPS",80,100,
          "XDNN configured 4/4; signed 1024x4096x4096 to FP32; 5 hot submissions through wait")
    for config,arms in (("1/4",["barrier-ab-01","barrier-ba-01"]),("4/4",["fc4-ab-01","fc4-ba-01"])):
        vals=two_orders(arms,lambda c:c["operations"]/c["wall_ns"]/1000)
        bound("int8_dual_"+config,vals,"TOPS",160,200,
              "parent common GO to both DONE, 1 cold + 5 warm per PD; "+config)
    read=receipt("reduce-large-01")
    bound("effective_read_single",[read[k]["steady"]["GB_s"] for k in ("pd0","pd1")],"GB/s",120,140,
          "64 MiB logical input per FP32 sum reduction, 5 warm calls; traffic counters unavailable")
    bound("effective_read_dual",two_orders(["reduce-ab-01","reduce-ba-01"],lambda c:c["steady"]["GB_s"]),
          "GB/s",240,280,"total logical input during 5 warm reductions per PD in a common span")
    eff=[]
    for name in ("sched-full","sched-reverse"):
        r=json.loads((root/(name+"-comparison.json")).read_bytes())
        if r["source"]!="device" or not all(x["count"]==1797 for x in r["runs"]):
            raise ValueError("device or equal-work evidence")
        eff.append(100*r["wall"]["efficiency_vs_sum"])
    bound("dual_scheduler",eff,"%",85,95,"1797 independent UCI records; dual rps / (single0 rps + single1 rps)")
    ranks=receipt("pool-01")["paired"]["ranks"]
    bound("pool_reuse",[100*r["warm_reused"]/r["warm_requests"] for r in ranks],"%",95,99,
          "2 PD-local pools; resident reopen and recycled scratch; no graph integration assumed")
    rows.append(dict(metric="pool_hot_api", values=[r["api_ns"]/r["api_calls"]/1000 for r in ranks],
                     units="us", minimum_target=None, stretch_target=None, meets_target=None,
                     meets_stretch=None, scope="diagnostic mean acquire/release; excludes graph submit"))
    submit,=receipt("submit-full-01").values()
    if submit["graphs"]!=128 or submit["issued"]!=[0,256] or submit["timing"]["warmup_graphs"]!=16:
        raise ValueError("submit scope or device accounting")
    timing=submit["timing"]
    if timing["runtime_extra"]["n"]!=56 or timing["submit_plain"]["n"]!=56:
        raise ValueError("warm sample counts")
    bound("runtime_extra_p95",[timing["runtime_extra"]["p95_ns"]/1000],"us",1,0.5,
          "per two-kernel graph; subtract 12 measured SDK intervals for each traced submit; includes probe cost",True)
    return rows


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("device",type=Path)
    a=p.parse_args()
    print(json.dumps(matrix(a.device),indent=2))
