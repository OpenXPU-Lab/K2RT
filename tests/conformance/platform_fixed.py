"""Compare ordered batches by prompt index, and read isolated service phase counters."""
import argparse
import json
import re
from pathlib import Path
from statistics import median
import sys
from platform_applications import read, require, ticket

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"examples/minicpm"))
from fixed_batch import collect


def counters(path):
    out={}
    for line in path.read_text(encoding="utf8").splitlines():
        m=re.fullmatch(r'(vllm:[a-z_]+)\{([^{}]+)\} (\S+)',line)
        if not m:continue
        name,labels,value=m.groups()
        tags=dict(re.findall(r'(\w+)="([^"]+)"',labels))
        if tags.get("model_name")!="minicpm" or tags.get("engine")!="0":continue
        if name=="vllm:prompt_tokens_by_source_total" and tags.get("source")=="local_compute":
            out["computed_prompt_tokens"]=float(value)
        elif name in {"vllm:request_prefill_time_seconds_sum","vllm:request_prefill_time_seconds_count",
                      "vllm:prompt_tokens_cached_total"}:
            out[name]=float(value)
    return out


def process(folder):
    tasks=ticket(folder)
    require(tasks[0]==0 and tasks[1]>0,"device identity")
    d=folder/"fixed"; rows={}; perf={}
    for reqfile in sorted(d.glob("*.request.json")):
        name=reqfile.name.removesuffix(".request.json")
        req=read(reqfile); measured=read(d/(name+".json"))
        times=measured["choices"]
        raw=(d/(name+".sse")).read_bytes().splitlines()
        parsed,usage=collect(enumerate(raw),req["prompt"],req["max_tokens"])
        require(measured["usage"]==usage and all(x["ids"]==y["ids"] and x["prompt"]==y["prompt"] and
                [n for _,n in x["chunks"]]==[n for _,n in y["chunks"]] for x,y in zip(parsed,times)),name)
        begin,end=measured["start_ns"],measured["end_ns"]
        for t in times:
            stamps=[k for k,_ in t["chunks"]]
            require(begin<=stamps[0]<=stamps[-1]<=end and sorted(stamps)==stamps, "clock")
        rows[name]=dict(request=req,ids=[x["ids"] for x in parsed])
        p=dict(requests=len(times),computed_prompt_tokens=None,prefill_phase_sum_s=None,
               single_request_prefill_tps=None,wall_tps=usage["completion_tokens"]*1e9/(end-begin),
               ttft_ms_median=median((t["chunks"][0][0]-begin)*1e-6 for t in times),
               after_first_chunk_tps_median=median((len(t["ids"])-t["chunks"][0][1])*1e9/
                    (t["chunks"][-1][0]-t["chunks"][0][0]) for t in times))
        before,after=(d/f"{name}.{when}.prom" for when in ("before","after"))
        if before.is_file() and after.is_file():
            x,y=counters(before),counters(after)
            delta={k:y[k]-x[k] for k in x.keys()&y.keys()}
            if delta.get("vllm:request_prefill_time_seconds_count")==len(parsed) and \
               delta.get("vllm:request_prefill_time_seconds_sum",0)>0 and \
               delta.get("computed_prompt_tokens",0)+delta.get("vllm:prompt_tokens_cached_total",0)==usage["prompt_tokens"]:
                phase=delta["vllm:request_prefill_time_seconds_sum"]
                p.update(computed_prompt_tokens=delta["computed_prompt_tokens"],prefill_phase_sum_s=phase)
                if len(parsed)==1: p["single_request_prefill_tps"]=delta["computed_prompt_tokens"]/phase
        perf[name]=p
    require(len(rows)==11,"incomplete ordered plan")
    return rows,perf


def compare(a,b):
    rows,x=process(a);other,y=process(b)
    diffs={}
    require(rows.keys()==other.keys(),"batch names")
    for key,row in rows.items():
        require(row["request"]==other[key]["request"],key)
        for i,(s,t) in enumerate(zip(row["ids"],other[key]["ids"])):
            if s!=t: diffs[f"{key}/{i}"]=next(j for j,(u,v) in enumerate(zip(s,t)) if u!=v)
    def internal(r):
        return {k:[i for i,(l,h) in enumerate(zip(r[k+"-0"]["ids"],r[k+"-1"]["ids"])) if l!=h]
                for k in ("single-en","single-zh","same","mixed","reverse")}
    return dict(choices=sum(len(r["ids"]) for r in rows.values()),first_token_difference=diffs,
                control_self_difference=internal(rows),candidate_self_difference=internal(other),
                control=x,candidate=y)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("control",type=Path);p.add_argument("candidate",type=Path)
    a=p.parse_args()
    print(json.dumps(compare(a.control,a.candidate),indent=2,allow_nan=False))
