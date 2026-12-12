#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute MiniCPM online comparisons from raw loopback SSE and timings."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import sys


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from examples.minicpm.client import PROMPTS
from examples.minicpm.fixed_batch import EN, ZH, collect


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_bytes())


def streams(group):
    name = group["group"]
    expected = list(zip(group["prompt_ids"], group["token_ids"], strict=True))
    width = len(expected)
    count = group["http_requests"]
    require(width == group["requests"] and sum(len(row) for _, row in expected) == group["tokens"], "choice inventory")
    require(name != "controlled-eight" or (width == 8 and count == 2), "controlled wave size")
    if name == "controlled-eight":
        return [(name+"-lead-00",expected[:1]),(name+"-tail",expected[1:])]
    if count == 1 and width > 1:
        return [(name,expected)]
    require(count == width, "HTTP request inventory")
    return [(f"{name}-{i:02d}",[row]) for i,row in enumerate(expected)]


def verify_stream(raw, request, rows, timings):
    prompts = [prompt for prompt,_ in rows]
    count = len(rows[0][1])
    fields = {"model","max_tokens","temperature","stream","ignore_eos","return_token_ids","stream_options","prompt"}
    require(set(request)==fields and request["model"]=="minicpm" and request["max_tokens"]==count and request["temperature"]==0 and
            all(request[k] is True for k in ("stream","ignore_eos","return_token_ids")) and
            request["stream_options"]=={"include_usage":True}, "changed request settings")
    prompt = request["prompt"]
    tokenizer = {PROMPTS["en"]: [EN], PROMPTS["zh"]: [ZH]}
    require((tokenizer.get(prompt) if isinstance(prompt,str) else prompt)==prompts, "changed request input")
    lines = raw.splitlines()
    parsed, _ = collect(enumerate(lines),prompts,count)
    require([row["ids"] for row in parsed]==[ids for _,ids in rows], "raw token mismatch")
    wire_clock = {}
    for row, events in zip(parsed,timings,strict=True):
        for (index,count),(stamp,recorded) in zip(row["chunks"],events,strict=True):
            require(count==recorded and wire_clock.setdefault(index,stamp)==stamp, "SSE token timing event does not match wire order")
    clock_order = [stamp for _,stamp in sorted(wire_clock.items())]
    require(clock_order==sorted(clock_order), "SSE stream timestamps moved backwards")
    ids = {json.loads(line[5:])["id"] for line in lines if line.startswith(b"data:") and line[5:].strip()!=b"[DONE]"}
    require(len(ids)==1 and all(isinstance(value,str) and value for value in ids), "SSE request ID mismatch")
    return ids.pop()


def verify_timing(group):
    wall = group["wall_ns"]
    stamps = group["ttft_ns"]
    events = group["token_events"]
    require(type(wall) is int and wall>0 and len(stamps)==group["requests"] and
            all(type(ns) is int and 0<ns<=wall for ns in stamps),"invalid request durations")
    for tokens, row in zip(group["token_ids"],events,strict=True):
        times = [ns for ns,_ in row]
        require(row and times==sorted(times) and all(type(ns) is int and ns>=0 and type(count) is int and count>0 for ns,count in row)
                and sum(count for _,count in row)==len(tokens),"invalid token event counts")
    begins = [row[0][0]-ttft for row,ttft in zip(events,stamps,strict=True)]
    require(min(begins)>=0 and max(row[-1][0] for row in events)<=min(begins)+wall,"token timestamp outside its request group")
    if "request_begin_ns" in group:
        require(group["request_begin_ns"]==begins,"client request start and TTFT disagree")
    if "start_ns" in group:
        require(all(begin==group["start_ns"] for begin in begins) and group["end_ns"]-group["start_ns"]==wall,
                "indexed request timestamps disagree")
    ends = group.get("request_end_ns")
    request_wall = group.get("request_wall_ns")
    if ends is None and request_wall:
        require(all(type(ns) is int and ns>0 for ns in request_wall),"invalid per-request wall interval")
        ends = [begin+elapsed for begin,elapsed in zip(begins,request_wall,strict=True)]
    if ends is not None:
        require(all(type(end) is int and end>=row[-1][0] for end,row in zip(ends,events,strict=True)) and
                max(ends)-min(begins)==wall,"client request end and group wall disagree")
    return begins


def verify_arm(arm, raw_file, request_file, timing_file=None):
    require(arm["arm"] in ("control","k2rt","fast","reuse"), "unexpected provider label")
    groups = arm["requests"]
    require(len(groups)>=4 and len({group["group"] for group in groups})==len(groups), "incomplete or duplicated request groups")
    ids = {}
    for group in groups:
        entries = streams(group)
        require(group.get("files",[name for name,_ in entries])==[name for name,_ in entries], "stream names changed")
        begins = verify_timing(group)
        index = 0
        for name, rows in entries:
            require(re.fullmatch("[a-z0-9-]+",name) and name not in ids, "invalid stream name")
            raw = raw_file(name)
            require(sha256(raw).hexdigest()==arm["sse_sha256"][name], "SSE digest mismatch")
            events = group["token_events"][index:index+len(rows)]
            ids[name] = verify_stream(raw,request_file(name),rows,events)
            client = timing_file(name) if timing_file else None
            if client is not None:
                require(len(rows)==1 and client["begin_ns"]==begins[index] and client["token_events"]==events[0] and
                        events[0][-1][0]<=client["end_ns"]<=min(begins)+group["wall_ns"], "client request receipt and timing disagree")
            index += len(rows)
    require(set(ids)==set(arm["sse_sha256"]) and len(set(ids.values()))==len(ids), "SSE stream inventory")
    require(arm.get("request_ids",ids)==ids, "receipt request identity mismatch")
    return arm


def portable(root):
    arm = load(root/"benchmark.json")
    require(arm.get("schema")==1, "unknown client capture format")
    return verify_arm(arm,lambda name:(root/f"{name}.sse").read_bytes(),
                      lambda name:load(root/f"{name}.request.json"),
                      lambda name:load(root/f"{name}.json") if (root/f"{name}.json").is_file() else None)


def guarded(path):
    receipt = load(path)
    require(receipt["passed"] and receipt["cases"], "incomplete guarded window")
    arms = []
    for case in receipt["cases"]:
        logs = case["logs"]
        arm = json.loads(logs["vllm14_result.json"])
        require(arm["passed"] and case["passed"] and case["delta"][0]==0<case["delta"][1]
                and arm["cleanup"]["server_exit"]==0, "guarded route or exit did not pass")
        owner = arm["owner"]
        expected_core = None if arm["arm"]=="control" else receipt["files"]["lib/libk2rt.so"]
        require(owner["provider_sha256"]==arm["provider_sha256"] and owner["core_sha256"]==expected_core and
                (arm["arm"]=="control" or arm["provider_sha256"]==receipt["files"]["lib/libk2rt-vllm.so"]),
                "guarded provider identity mismatch")
        completion = case["post"]
        require(not completion["compute_holders"] and all(d["state"]=="RUNNING" and d["hbm_pages"]==0
                    for d in completion["devices"].values()), "device ownership or HBM did not retire")
        scratch = arm.get("resident_scratch")
        require((scratch is not None)==(arm["arm"]=="reuse"), "scratch reuse evidence mismatch")
        if scratch:
            require(scratch["hits"]>0 and scratch["misses"]>0 and 0<scratch["peak_bytes"]<=24<<20,
                    "scratch reuse evidence out of bounds")
        ipc = arm["cleanup"].get("ipc")
        if ipc is not None:
            require(not ipc["remaining_owned_shm"], "worker retained an owned POSIX shared-memory object")
            arm["ipc"] = dict(observed_owned_shm=ipc["observed_owned_shm"],
                              unattributed_new_names=len(ipc["new_unattributed_shm"]),
                              tracker_warnings=ipc["tracker_warnings"])
        verify_arm(arm,lambda name:logs[f"requests/{name}.raw"].encode(),
                   lambda name:json.loads(logs[f"requests/{name}.request.json"]),
                   lambda name:json.loads(logs[f"requests/{name}.json"]) if f"requests/{name}.json" in logs else None)
        arm["physical_tasks"] = case["delta"]
        arm["peak_hbm_bytes"] = [max(s[1][pd][3] for s in case["samples"]) for pd in (0,1)]
        arms.append(arm)
    return arms


def distribution(values):
    data = sorted(x for x in values if x is not None)
    if not data:
        return None
    return dict(min=data[0],median=median(data),p95=data[(95*len(data)+99)//100-1],max=data[-1])


def outputs(group):
    return [(tuple(p),tuple(y)) for p,y in zip(group["prompt_ids"],group["token_ids"],strict=True)]


def check_groups(reference, observed):
    result = []
    for a,b in zip(reference,observed,strict=True):
        require(all(a[k]==b[k] for k in ("group","requests","http_requests","tokens","prompt_ids")), "workload changed")
        x,y = outputs(a),outputs(b)
        first = Counter(next((i for i,(u,v) in enumerate(zip(p[1],q[1],strict=True)) if u!=v), "equal")
                        for p,q in zip(x,y,strict=True))
        order = lambda g,z: [row for _,row in sorted(zip((events[0][0] for events in g["token_events"]),z,strict=True))]
        result.append(dict(group=b["group"],choices=b["requests"],http_requests=b["http_requests"],tokens=b["tokens"],
                           first_difference_counts={str(pos):n for pos,n in first.items()},
                           complete_sequence_multiset_equal=Counter(x)==Counter(y), equal_in_first_token_order=order(a,x)==order(b,y)))
    return result


def summarize(arms):
    require(len(arms)>=2 and len({arm["arm"] for arm in arms})>=2, "need two provider modes")
    if any("pair" in arm for arm in arms):
        require(len({arm["pair"] for arm in arms})==1 and len({arm["run"] for arm in arms})==len(arms),"comparison run identities")
    result = []
    seen = {}
    for arm in arms:
        rows = []
        for group in arm["requests"]:
            tpot = [(events[-1][0]-events[0][0])/(len(ids)-events[0][1]) if len(ids)>events[0][1] else None
                    for ids,events in zip(group["token_ids"],group["token_events"],strict=True)]
            rows.append(dict(group=group["group"],wall_ns=group["wall_ns"],tokens=group["tokens"],
                             tokens_per_second=1e9*group["tokens"]/group["wall_ns"],ttft_ns=distribution(group["ttft_ns"]),
                             tpot_ns=distribution(tpot),request_wall_ns=distribution(group.get("request_wall_ns",[]))))
        label = arm["arm"]
        summary = dict(arm=label,verified_sse=len(arm["sse_sha256"]),requests=rows,
                       compared_to_first=check_groups(arms[0]["requests"],arm["requests"]))
        for key in ("ready_ns","physical_tasks","peak_hbm_bytes","arena_mib","resident_scratch","local_model","ipc"):
            if key in arm:
                summary[key] = arm[key]
        if label in seen:
            summary["compared_to_same_provider_first"] = check_groups(seen[label],arm["requests"])
        seen.setdefault(label,arm["requests"])
        result.append(summary)
    return result


def recorded(path):
    """Audit public timing denominators and preserve the strict per-index result."""
    data = load(path)
    require(data["schema"] == 1 and data["timing_source"] == "client monotonic clock", "receipt schema")
    require(data["context_limit"] == 512, "context contract")
    plans = (("control", "fast"), ("control", "fast", "fast", "control"),
             ("control", "reuse", "reuse", "control"))
    results = []
    for i, (run, plan) in enumerate(zip(data["experiments"], plans, strict=True)):
        require(tuple(a["arm"] for a in run["arms"]) == plan, "window order")
        single = 128 if i else 32
        workload = [("warm", 8), ("single-en", single), ("single-zh", single), ("eight", 256)]
        if i:
            workload += [(k, 256) for k in ("ordered-same", "ordered-mixed", "controlled-eight")]
        for arm in run["arms"]:
            source, peer = arm["physical_tasks"]
            require(source == 0 and peer > 0 and arm["peak_hbm_bytes"][0] == 0, "physical dispatch")
            require([(g["group"], g["tokens"]) for g in arm["requests"]] == workload, "workload")
            require(arm["verified_sse"] == sum(g["http_requests"] for g in arm["compared_to_first"]),
                    "stream count")
            mismatch = {}
            for row, comparison in zip(arm["requests"], arm["compared_to_first"], strict=True):
                key = row["group"]
                require(key == comparison["group"] and comparison["tokens"] == row["tokens"], "group")
                require(row["wall_ns"] > 0 and row["tokens_per_second"] == 1e9 * row["tokens"] / row["wall_ns"],
                        "client clock")
                counts = comparison["first_difference_counts"]
                require(sum(counts.values()) == comparison["choices"] and
                        all(type(n) is int and n > 0 for n in counts.values()), "output comparisons")
                unequal = comparison["choices"] - counts.get("equal", 0)
                if unequal:
                    mismatch[key] = unequal
            results.append(dict(window=run["experiment"], arm=arm["arm"],
                                eight_tps=arm["requests"][3]["tokens_per_second"],
                                peak_pd1_bytes=arm["peak_hbm_bytes"][1],
                                index_differences_from_first=mismatch))
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("runs",nargs="*",type=Path)
    parser.add_argument("--receipt",type=Path,help="guarded device run with retained raw SSE")
    parser.add_argument("--recorded", type=Path, help="audit a public summary without private streams")
    options = parser.parse_args()
    if options.recorded:
        if options.runs or options.receipt:
            parser.error("public summary and raw evidence are separate inputs")
        print(json.dumps(recorded(options.recorded), indent=2, allow_nan=False))
        return
    if bool(options.receipt)==bool(options.runs):
        parser.error("supply run directories or one guarded receipt")
    arms = guarded(options.receipt) if options.receipt else [portable(path) for path in options.runs]
    print(json.dumps({"schema":1,"timing_source":"client monotonic clock","arms":summarize(arms)},indent=2,allow_nan=False))


if __name__=="__main__":
    main()
