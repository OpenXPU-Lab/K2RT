"""Compare two ordinary upstream client captures and identify the first differing output token."""
import argparse
import json
from pathlib import Path
from compare_serving import metrics, require
from standard import LOCK


def read_capture(folder):
    plan=json.loads((folder/"requests.json").read_bytes())
    run=json.loads((folder/"results.json").read_bytes())
    candidates=[m for m in LOCK["models"].values() if (m["repo"],m["revision"])==(plan["repo"],plan["revision"])]
    require(len(candidates)==1 and run["local_assets"]==candidates[0]["files"],"checkpoint assets")
    require(plan["vllm"]==run["server_version"]==LOCK["vllm"]["version"],"upstream version")
    rows=sorted(run["requests"],key=lambda r:r["id"])
    require([r["id"] for r in rows]==list(range(len(plan["prompts"]))),"request association")
    for prompt,r in zip(plan["prompts"],rows,strict=True):
        require(r["prompt_len"]==len(prompt) and r["output_tokens"]==len(r["output_ids"])==plan["max_tokens"] and
                all(type(i) is int and i>=0 for i in r["output_ids"]),"token receipt")
    summary=metrics(rows,run["metrics"]["duration_s"])
    require(all(run["metrics"].get(k)==v for k,v in summary.items() if k!="server_prefill_tps"),"client metrics mismatch")
    return plan,rows,run["metrics"]


def compare(a,b):
    pa,ra,ma=read_capture(a)
    pb,rb,mb=read_capture(b)
    require(pa==pb,"input tokens or workload differ")
    differences=[]
    for left,right in zip(ra,rb,strict=True):
        unequal=[i for i,(x,y) in enumerate(zip(left["output_ids"],right["output_ids"],strict=True)) if x!=y]
        if unequal:
            i=unequal[0]
            differences.append(dict(request_id=left["id"],first_index=i,different_tokens=len(unequal),
                                    left_token=left["output_ids"][i],right_token=right["output_ids"][i]))
    return dict(client_requests=len(ra),matching_requests=len(ra)-len(differences),first_differences=differences,
                left_absolute_metrics=ma,right_absolute_metrics=mb,admitted_hardware_speed_ratio=None,
                remaining=["worker-loaded weights","server precision and kernel traces","device identity and residency",
                           "same warmup, KV settings, hardware memory samples and serving configuration"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("left",type=Path)
    p.add_argument("right",type=Path)
    a=p.parse_args()
    print(json.dumps(compare(a.left,a.right),indent=2,allow_nan=False))
