"""Prepare and measure fixed-token requests against an explicitly selected upstream vLLM server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha1, sha256
import json
from pathlib import Path
import random
import re
from time import monotonic_ns
from urllib.request import Request, urlopen
from compare_serving import metrics, require

LOCK=json.loads(Path(__file__).with_name("models.lock.json").read_bytes())


def phase_counters(raw, model):
    """Read only the four upstream Prometheus counters with a single engine identity."""
    names={"vllm:request_prefill_time_seconds_count","vllm:request_prefill_time_seconds_sum",
           "vllm:prompt_tokens_total","vllm:prompt_tokens_cached_total"}
    counters={}
    for line in raw.splitlines():
        match=re.fullmatch(r'([^\s{]+)\{([^}]*)\}\s+([^\s]+)',line)
        if not match or match[1] not in names:
            continue
        labels={key:json.loads(value) for key,value in re.findall(r'(\w+)=("(?:\\.|[^"\\])*")',match[2])}
        if labels.get("model_name")!=model or not labels.get("engine"):
            continue
        key=(match[1],labels["engine"])
        require(key not in counters,"duplicate phase series")
        counters[key]=float(match[3])
    return counters


def phase_rate(before, after, rows, concurrency):
    import math
    if concurrency!=1 or before.keys()!=after.keys() or len(before)!=4 or len({k[1] for k in before})!=1:
        return None
    delta={k[0]:after[k]-v for k,v in before.items()}
    if any(not math.isfinite(d) or d<0 for d in delta.values()):
        return None
    tokens=sum(r["prompt_len"] for r in rows)
    elapsed=delta["vllm:request_prefill_time_seconds_sum"]
    if (delta["vllm:request_prefill_time_seconds_count"]==len(rows) and elapsed>0 and
        delta["vllm:prompt_tokens_total"]==tokens and delta["vllm:prompt_tokens_cached_total"]==0):
        return tokens/elapsed
    return None


def check_snapshot(folder, model):
    verified={}
    for name,expected in model["files"].items():
        path=folder/name
        # Non-LFS Git objects include the canonical object header in their identity.
        h=sha256() if len(expected)==64 else sha1(b"blob "+str(path.stat().st_size).encode()+b"\0")
        with path.open("rb") as f:
            for block in iter(lambda:f.read(4<<20),b""):h.update(block)
        require(h.hexdigest()==expected,"different checkpoint asset "+name)
        verified[name]=expected
    require({p.name for p in folder.glob("*.safetensors")}==
            {n for n in verified if n.endswith(".safetensors")},"extra or missing shards")
    return verified


def make_plan(key, prompt_length, output_length, concurrency, count):
    require(all(type(n) is int and n>0 for n in (prompt_length,output_length,concurrency,count))
            and concurrency<=count,"invalid workload")
    rng=random.Random(816989)
    prompts=[[rng.randrange(1024,24000) for _ in range(prompt_length)] for _ in range(count)]
    model=LOCK["models"][key]
    return dict(repo=model["repo"],revision=model["revision"],vllm=LOCK["vllm"]["version"],
                concurrency=concurrency,max_tokens=output_length,prompts=prompts,temperature=0,
                prefix_caching=False,content="deterministic token IDs; independent of the public L4 prompts")


def run_one(base, body, idx, out):
    path=out/(str(idx)+".jsonl")
    chunks=[]
    usage=None
    done=False
    confirmed_prompt=False
    finish=None
    req=Request(base+"/v1/completions",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    start=monotonic_ns()
    with path.open("x",encoding="utf8") as trace,urlopen(req,timeout=900) as resp:
        for raw in resp:
            if not raw.strip():continue
            now=monotonic_ns()
            trace.write(json.dumps([now,raw.decode().rstrip()])+"\n")
            if raw.startswith(b":"):continue
            require(raw.startswith(b"data:") and not done,"unexpected stream record")
            data=raw[5:].strip()
            if data==b"[DONE]":
                done=True
                continue
            row=json.loads(data)
            require(not row.get("error"),"server error")
            usage=row.get("usage") or usage
            for c in row["choices"]:
                require(c["index"]==0,"wrong sequence")
                if c.get("prompt_token_ids") is not None:
                    require(not confirmed_prompt and c["prompt_token_ids"]==body["prompt"],"prompt token identity")
                    confirmed_prompt=True
                if c.get("finish_reason") is not None:
                    require(finish is None,"duplicate completion")
                    finish=c["finish_reason"]
                ids=c.get("token_ids") or []
                require(all(type(i) is int and i>=0 for i in ids),"invalid output token")
                if ids:chunks.append((now,ids))
    end=monotonic_ns()
    ids=[i for _,part in chunks for i in part]
    require(done and confirmed_prompt and finish=="length" and usage and usage["completion_tokens"]==len(ids)==body["max_tokens"] and
            usage["prompt_tokens"]==len(body["prompt"]),"missing token IDs, truncated generation or altered prompt")
    return dict(id=idx,prompt_len=len(body["prompt"]),output_tokens=len(ids),sent=start/1e9,
                first_token=chunks[0][0]/1e9,finished=end/1e9,output_ids=ids,
                last_content_ns=chunks[-1][0],first_chunk_tokens=len(chunks[0][1]),
                content_tpot_ms=(chunks[-1][0]-chunks[0][0])/1e6/(len(ids)-1)
                    if len(ids)>1 and len(chunks[0][1])==1 else None)


def collect(args, plan):
    """Operator has already started the server. This client never starts or changes one."""
    model=LOCK["models"][args.model]
    verified=check_snapshot(args.snapshot,model)
    base=args.base.rstrip("/")
    with urlopen(base+"/version",timeout=10) as resp:
        version=json.load(resp)["version"]
    require(version==plan["vllm"],"unexpected upstream vLLM version")
    with urlopen(base+"/v1/models",timeout=10) as resp:
        served=json.load(resp)["data"]
    require(any(m["id"]==args.served_name for m in served),"model alias unavailable")
    def snapshot_phase(name):
        if not args.metrics_model:
            return {}
        with urlopen(base+"/metrics",timeout=10) as resp:
            raw=resp.read().decode()
        (args.out/(name+".prom")).write_text(raw,encoding="utf8")
        return phase_counters(raw,args.metrics_model)
    def run(item):
        idx,tokens=item
        body=dict(model=args.served_name,prompt=tokens,max_tokens=plan["max_tokens"],temperature=0,
                  stream=True,ignore_eos=True,return_token_ids=True,add_special_tokens=False,
                  stream_options={"include_usage":True})
        return run_one(base,body,idx,args.out)
    before=snapshot_phase("before")
    start=monotonic_ns()
    with ThreadPoolExecutor(max_workers=plan["concurrency"]) as pool:
        rows=list(pool.map(run,enumerate(plan["prompts"])))
    total=(monotonic_ns()-start)/1e9
    after=snapshot_phase("after")
    summary=metrics(rows,total)
    summary["server_prefill_tps"]=phase_rate(before,after,rows,plan["concurrency"])
    return dict(local_assets=verified,server_version=version,served_name=args.served_name,
                metrics=summary,requests=rows,device_peak_memory_bytes=None,
                execution_location="requires independent server-side trace",
                loaded_checkpoint_identity="requires server manifest",
                comparison_admitted=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=("prepare","collect"))
    p.add_argument("model",choices=tuple(LOCK["models"]))
    p.add_argument("out",type=Path)
    p.add_argument("--input",type=int,default=128)
    p.add_argument("--output",type=int,default=256)
    p.add_argument("--concurrency",type=int,default=1)
    p.add_argument("--count",type=int,default=6)
    p.add_argument("--base")
    p.add_argument("--snapshot",type=Path)
    p.add_argument("--served-name")
    p.add_argument("--metrics-model",help="Prometheus model_name on an exclusive server for timed prefill")
    a=p.parse_args()
    plan=make_plan(a.model,a.input,a.output,a.concurrency,a.count)
    if a.mode=="collect" and not (a.base and a.snapshot and a.served_name):p.error("missing explicit server, snapshot or model alias")
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/"requests.json").write_text(json.dumps(plan)+"\n",encoding="utf8")
    if a.mode=="collect":
        result=collect(a,plan)
        (a.out/"results.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")
