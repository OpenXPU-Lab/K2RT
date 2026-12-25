"""Offline replay of the upstream-model serving reference using per-request timestamps."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median


def require(condition, message):
    if not condition:
        raise ValueError(message)


def metrics(events, duration):
    require(events and math.isfinite(duration) and duration>0,"empty batch or invalid duration")
    for r in events:
        require(0<=r["sent"]<=r["first_token"]<=r["finished"] and r["prompt_len"]>0
                and type(r["output_tokens"]) is int and r["output_tokens"]>0,"incomplete request")
    require(duration+1e-6>=max(r["finished"] for r in events)-min(r["sent"] for r in events),"batch clock")
    tpots=[1000*(r["finished"]-r["first_token"])/(r["output_tokens"]-1) for r in events if r["output_tokens"]>1]
    return dict(requests=len(events),duration_s=duration,output_tps=sum(r["output_tokens"] for r in events)/duration,
                ttft_median_ms=median((r["first_token"]-r["sent"])*1000 for r in events),
                e2e_median_ms=median((r["finished"]-r["sent"])*1000 for r in events),
                tpot_median_ms=median(tpots) if tpots else None,server_prefill_tps=None)


def published(folder):
    locked=json.loads((folder/"pins.json").read_bytes())
    raw=(folder/"l4.jsonl").read_bytes()
    require(sha256(raw).hexdigest()==locked["l4_sha256"],"unexpected public raw benchmark")
    rows=[json.loads(line) for line in raw.splitlines()]
    results=[]
    for row in rows:
        m=row["metrics"]
        if row["experiment"]!="serving" or (m["model"],m["server"])!=("Qwen/Qwen3-1.7B","int8"):
            continue
        require(row["env"]["vllm"]==locked["vllm"]["version"] and row["env"]["gpu"]=="NVIDIA L4","environment")
        requests=m["requests"]
        events=[dict(zip(requests["columns"],r,strict=True)) for r in requests["rows"]]
        require(len(events)==m["summary"]["completed"] and m["summary"]["errors"]==0 and
                len(set(e["id"] for e in events))==len(events),"request count")
        replay=metrics(events,m["summary"]["duration_s"])
        require(math.isclose(replay["output_tps"],m["summary"]["output_throughput"],rel_tol=1e-6),"throughput")
        require(math.isclose(replay["ttft_median_ms"],m["summary"]["ttft_ms"]["p50"],abs_tol=.001),"TTFT")
        results.append(dict(run_id=row["run_id"],workload=m["workload"],load=m["load"],
                prompt_range=[min(e["prompt_len"] for e in events),max(e["prompt_len"] for e in events)],
                output_range=[min(e["output_tokens"] for e in events),max(e["output_tokens"] for e in events)],**replay))
    start,=[r["metrics"] for r in rows if r["experiment"]=="server_start" and
            (r["metrics"]["model"],r["metrics"]["label"])==("Qwen/Qwen3-1.7B","int8")]
    require(len(results)==9 and "--no-enable-prefix-caching" in start["args"]
            and any("Int8" in kernel for kernel in start["kernels"]),"benchmark source contract")
    return dict(backend="external_L4",model_memory_gib=start["model_memory_gib"],kv_budget_gib=start["kv_cache_memory_gib"],
                process_peak_memory=None,loaded_weight_digest=None,exact_prompt_ids=None,
                eligible_for_device_speed_ratio=False,runs=results)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("public_evidence",type=Path)
    print(json.dumps(published(p.parse_args().public_evidence),indent=2))
