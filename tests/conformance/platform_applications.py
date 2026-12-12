"""Replay full SD and streaming MiniCPM acceptance from raw application files."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def ticket(folder):
    receipt = read(folder / "summary.json")
    require(receipt["name"] == folder.name and receipt["safe"] and receipt["status"] == "pass", str(folder))
    require((folder / receipt["final"]).is_dir() and len(receipt["counts"]) == 2, "missing cleanup")
    return receipt["counts"]


def fields(line):
    return dict(re.findall(r"\b(\w+)=([^\s]+)", line))


def sd_run(folder):
    tasks = ticket(folder)
    data = folder / "outputs"
    pipeline = read(data / "pipeline.json")
    prep = read(data / "prepare.json")
    logs = (data / "device.log").read_text().splitlines()
    rows = [fields(x) for x in logs if x.startswith("step=")]
    require([int(r["step"]) for r in rows] == list(range(1, 21)), "incomplete U-Net")
    raw_outputs = [f"step{i:02d}.bin" for i in range(1, 21)] + ["device-output.bin", "k200.png"]
    artifacts = {p: digest(data / p) for p in (*pipeline["inputs_sha256"], *raw_outputs)}
    require(len(pipeline["inputs_sha256"]) == 4 and prep["hashes"] == pipeline["inputs_sha256"], "SD inputs")
    for key, h in pipeline["inputs_sha256"].items():
        require(artifacts[key] == h, key)
    require(all((data / k).stat().st_size == 4 * 4 * 64 * 64 for k in raw_outputs[:20]), "latent bytes")
    require((data / "device-output.bin").stat().st_size == 3 * 512 * 512 * 4, "raw VAE shape")
    vae = read(data / "vae-k200.json")
    require(vae["png_sha256"] == artifacts["k200.png"] and vae["latent_sha256"] == artifacts["step20.bin"],
            "endpoints")
    pools = {}
    for name in ("device.log", "vae-device.log"):
        lines = [fields(x) for x in (data / name).read_text().splitlines() if x.startswith("k2rt_scratch ")]
        if lines:
            require(len(lines) == 1, "multiple scratch receipts")
            p = {k: int(v) for k,v in lines[0].items()}
            require(p["backing"] == 1 and p["live"] == p["retired"] == 0 and
                    p["peak_live"] <= p["capacity"] and p["reused"] <= p["granted"], name)
            pools[name] = p
    sampler = [fields(line) for line in logs if line.startswith("k2rt_sampler ")]
    require(len(sampler) <= 1 and tasks[0] > 0 and tasks[1] == 0, "SD device identity")
    return dict(run=folder.name, cold_png_s=pipeline["process_to_png_s"], outputs=artifacts, tasks=tasks,
                unet_ms=float(next(fields(x)["trajectory_ms"] for x in logs if x.startswith("trajectory_ms"))),
                unet_forward_ms=sum(float(r["batch2_pair_ms"]) for r in rows), pools=pools,
                vae_process_s=vae["vae_process_s"], sampler=sampler)


def stream(folder, stem):
    row = read(folder / (stem + ".json"))
    req = read(folder / (stem + ".request.json"))
    require(row["request"] == req and row["http"] == 200 and row["ok"] and row["sse_done"], stem)
    records = [s.removeprefix("data: ") for s in (folder / (stem + ".sse")).read_text(encoding="utf-8").splitlines()
               if s.startswith("data: ")]
    require(records[-1] == "[DONE]" and len(records) > 2, "incomplete SSE")
    chunks = [json.loads(s) for s in records[:-1]]
    choices = [c for chunk in chunks for c in chunk["choices"]]
    ids = [t for c in choices for t in c.get("token_ids") or []]
    prompt = [t for c in choices for t in c.get("prompt_token_ids") or []]
    events = row["token_events"]
    sizes = [len(c["token_ids"]) for c in choices if c.get("token_ids")]
    require(sizes == [q for _,q in events] and ids == row["ids"] and prompt == row["prompt_token_ids"], stem)
    usage = chunks[-1]["usage"]
    require(usage == row["usage"] and len(prompt) == usage["prompt_tokens"] and
            len(ids) == usage["completion_tokens"] == req["max_tokens"], "token accounting")
    begin, end = row["begin_ns"], row["end_ns"]
    times = [t for t,_ in events]
    require(begin <= times[0] and times == sorted(times) and times[-1] <= end and end > begin, "token times")
    require(req["temperature"] == 0 and req["ignore_eos"], "sampling changed")
    return dict(stem=stem, group=row["group"], model=req["model"], prompt=prompt, generated=ids,
                h=sha256(json.dumps(ids,separators=(",", ":")).encode()).hexdigest(),
                n=len(ids), begin=begin, end=end, ttft_ms=(times[0]-begin)*1e-6,
                decode_tps=(len(ids)-sizes[0])*1e9/(times[-1]-times[0]), request=req)


def llm_run(folder):
    counts = ticket(folder)
    d = folder / "ids"
    rows = [stream(d, path.name.removesuffix(".request.json")) for path in sorted(d.glob("*.request.json"))]
    require(rows and counts[0] == 0 and counts[1] > 0, "empty or wrong PD")
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)
    require(set(by_group) == {"warm","en-0","en-1","zh-0","zh-1","batch-0","batch-1"}, "missing group")
    summaries = {r["group"]:r for r in read(d / "summary.json")}
    groups = {}
    for key, rs in by_group.items():
        require(len(rs) == (8 if key.startswith("batch") else 1), key)
        span = max(r["end"] for r in rs) - min(r["begin"] for r in rs)
        n = sum(r["n"] for r in rs)
        # Launcher includes the barrier, HTTP session setup and joining all clients.
        outer = summaries[key]
        require(outer["wall_ns"] >= span and outer["tokens"] == n and outer["requests"] == len(rs), key)
        groups[key] = dict(wall_tps=n*1e9/outer["wall_ns"], wall_ns=outer["wall_ns"], token_count=n,
                           ttft_ms=[r["ttft_ms"] for r in rs],
                           after_first_chunk_median_tps=median(r["decode_tps"] for r in rs),
                           sequences=dict(Counter(r["h"] for r in rs)))
    return {r["stem"]:r for r in rows},dict(run=folder.name,groups=groups,tasks=counts)


def compare(device, baseline, candidate, sds):
    sd = [sd_run(device / name) for name in sds]
    reference = sd[0]["outputs"]
    for r in sd:
        require(r.pop("outputs") == reference, "SD output mismatch "+r["run"])
    left, a = llm_run(device / baseline)
    right, b = llm_run(device / candidate)
    require(set(left) == set(right), "request sets")
    diffs = {}
    for k in left:
        x,y=left[k],right[k]
        require(x["prompt"] == y["prompt"] and x["request"] == y["request"], k)
        if x["generated"] != y["generated"]:
            diffs[k] = next(j for j,(v,w) in enumerate(zip(x["generated"],y["generated"])) if v!=w)
    return dict(sd=sd, sd_fingerprints=reference,
                minicpm=dict(control=a,candidate=b,requests=len(left),first_divergent_token=diffs,
                             pure_prefill_tps=None, hardware_busy_fraction=None))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("device",type=Path)
    p.add_argument("--control",default="vllm-control-01")
    p.add_argument("--candidate",default="vllm-k2rt-01")
    p.add_argument("--sd",nargs="+",default=["sd53-image-03","sdpool-image-01","sdpool-image-02","sd53-image-04"])
    args=p.parse_args()
    print(json.dumps(compare(args.device,args.control,args.candidate,args.sd),indent=2,allow_nan=False))
