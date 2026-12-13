#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify W15 guarded evidence and emit only the published aggregate contract."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_vllm14 import check_groups, guarded, load, require, summarize


ORDER = ("control", "reuse", "reuse", "control")
WORKLOAD = (
    ("warm", 1, 1, 8), ("single-en", 1, 1, 128), ("single-zh", 1, 1, 128),
    ("eight", 8, 8, 256), ("ordered-same", 8, 1, 256), ("ordered-mixed", 8, 1, 256),
    ("controlled-eight", 8, 2, 256),
)
LEGACY_ABI = "bb481d8bd9b58d1a0fd431bf66375266e3640161f3a6543e2813c6388e3c2196"
PROFILE = "vllm-cpu-0.25.1-w8a16-retirement-abba"
ARENA_PROFILES = {
    2688: PROFILE,
    2492: "vllm-cpu-0.25.1-w8a16-retirement-abba-arena-2492",
}
FAILURE_PROFILE = "vllm-cpu-0.25.1-w8a16-startup-failure-arena-2304"


def verify_arena(case, arm, arena_mib, *, ready=True):
    """Bind the planned command, worker mode and actual provider allocation size."""
    expected = ["--arm", arm["arm"], "--suite", "full", "--arena-mib", str(arena_mib), "--compact-scales"]
    argv = case["request"]["argv"]
    require(argv[-len(expected):]==expected and all(argv.count(flag)==1 for flag in expected[::2]),
            "guarded launch plan does not bind arena or compact scales")
    candidate = arm["arm"]=="reuse"
    require(arm["suite"]=="full" and arm["arena_mib"]==(arena_mib if candidate else None)
            and arm["ready"] is ready
            and (not ready or arm["host_correction"] is candidate), "online candidate mode or arena changed")
    log = case["logs"]["server.log"]
    marker = r"(?m)^(?:\(\w+ pid=\d+\) )?K2RT_W8 "
    sizes = re.findall(marker+r"initialized ordinal=0 pd=1 warmup=2 mixed=1 arena_mib=(\d+)$",log)
    require(sizes==([str(arena_mib)] if candidate else []), "actual provider arena differs from the plan")
    for mode in ("host_correction=avx_f16c", "scratch_reuse=1", "lazy_factors=1"):
        require(len(re.findall(marker+re.escape(mode)+r"$",log))==int(candidate),
                "actual provider execution mode changed")


def verify_retirement(arm, log, saved):
    pid = str(arm["owner"]["pid"])
    require(re.search(r"\[shutdown\] API server: stopping engine client mode=drain timeout=15s", log)
            and re.search(r"\[shutdown\] Executor: all workers exited gracefully", log)
            and "force killing remaining processes" not in log and "worker_retire_error=" not in log,
            "graceful shutdown evidence")
    markers = re.findall(r"(?m)^(?:\(Worker pid=(\d+)\) )?K2RT_W8 worker_retired pid=(\d+)$", log)
    hooks = re.findall(r"(?m)^(?:\(\w+ pid=\d+\) )?K2RT_W8 worker_lifecycle_hook pid=(\d+)$", log)
    scale = re.findall(r"(?m)^K2RT_W8 scale_retired pid=(\d+) h2d=(\d+) peak=(\d+) live_at_close=(\d+)$", log)
    candidate = arm["arm"] == "reuse"
    details = dict(arm=arm["arm"], worker_retired=candidate, worker_hook=candidate, shutdown_timeout_s=15)
    if candidate:
        require(pid in hooks and markers in ([(pid, pid)], [("", pid)]) and arm["resident_scratch"]["owner_close_observed"],
                "explicit close was not observed on the executing worker")
        require(len(scale)==1 and scale[0][0]==pid, "scale counters are not from the executing worker")
        transferred, peak, live = map(int,scale[0][1:])
        require(0<live<=peak<=transferred, "scale counter bounds")
        details["weight_scales"] = dict(h2d_bytes=transferred,peak_bytes=peak,live_at_close_bytes=live)
    else:
        require(not markers and not hooks and not scale and arm["provider_sha256"]==LEGACY_ABI, "legacy control identity")
    require(saved==details, "worker retirement result differs from the server evidence")
    return details


def verify_window(case):
    before, after = case["pre"], case["post"]
    require(before["services"]==after["services"] and before["boot_id"]==after["boot_id"], "service or boot identity changed")
    delta = []
    for domain in ("0","1"):
        start, stop = before["devices"][domain], after["devices"][domain]
        for point in (start,stop):
            require(point["state"]=="RUNNING" and point["error"]=="no error" and point["resets"]==0 and
                    point["hbm_pages"]==0 and not point["sessions"], "device health or retirement changed")
        counters = [b-a for a,b in zip(start["issued_by_queue"],stop["issued_by_queue"],strict=True)]
        require(len(counters)==8 and min(counters)>=0,"physical queue counter change")
        delta.append(sum(counters))
    require(delta==case["delta"] and delta[0]==0<delta[1], "physical route or case queue totals changed")
    require(not before["compute_holders"] and not after["compute_holders"], "device owner at an idle boundary")
    samples = case["samples"]
    require(bool(samples) and all(a[0]<b[0] for a,b in zip(samples,samples[1:])), "device sample clock order")
    for _, devices in samples:
        require(len(devices)==2 and all(point[:3]==["RUNNING","no error",0] and integer(point[3])
                                       for point in devices), "device health during the window")


def failed_startup_summary(path):
    evidence = path.read_bytes()
    raw = json.loads(evidence)
    require(raw["passed"] is False and len(raw["cases"])==2, "expected stopped startup sweep")
    control_case, failure_case = raw["cases"]
    control = json.loads(control_case["logs"]["vllm14_result.json"])
    failed = json.loads(failure_case["logs"]["vllm14_result.json"])
    require((control["arm"],failed["arm"])==ORDER[:2] and control["passed"] is True
            and control_case["passed"] is True and control_case["rc"]==0
            and control["provider_sha256"]==LEGACY_ABI and control["cleanup"]["server_exit"]==0
            and failed["provider_sha256"]==raw["files"]["lib/libk2rt-vllm.so"]
            and failure_case["rc"]==failed["cleanup"]["server_exit"]==1
            and all(failed[k]==control[k] for k in ("local_model","shared_assets","qcache_key","versions"))
            and failed["local_model"] is True and bool(failed["shared_assets"])
            and not any(name.startswith("requests/") for name in failure_case["logs"]),
            "startup failure or paired control identity changed")
    for case, arm in ((control_case,control),(failure_case,failed)):
        verify_window(case)
        verify_arena(case,arm,2304,ready=arm is control)
    log = failure_case["logs"]["server.log"]
    require(re.search(r"weight prep failed .*k200_w8a16_upload_weight rc=-8\); CPU fallback",log)
            and re.search(r"k200_w8a16_fc rc=-5",log)
            and "vLLM exited before readiness" in failure_case["stderr"], "missing allocation-failure evidence")
    peak = lambda case: [max(s[1][pd][3] for s in case["samples"]) for pd in (0,1)]
    output = dict(
        schema=1,profile=FAILURE_PROFILE,receipt_sha256=sha256(evidence).hexdigest(),arena_mib=2304,
        physical_tasks=failure_case["delta"],peak_hbm_bytes=peak(failure_case),
        baseline_peak_hbm_bytes=peak(control_case),returned_sse=0,healthy_idle_after=True,
        upload_status=-8,subsequent_fc_status=-5,plugin_reported_cpu_fallback=True,
    )
    verify_failed_public(output)
    return output


def verify_failed_public(data, arena_mib=None):
    keys = {"schema","profile","receipt_sha256","arena_mib","physical_tasks","peak_hbm_bytes",
            "baseline_peak_hbm_bytes","returned_sse","healthy_idle_after","upload_status",
            "subsequent_fc_status","plugin_reported_cpu_fallback"}
    require(set(data)==keys and data["schema"]==1 and data["profile"]==FAILURE_PROFILE
            and re.fullmatch("[0-9a-f]{64}",data["receipt_sha256"])
            and data["arena_mib"]==2304 and arena_mib in (None,2304)
            and data["returned_sse"]==0 and data["healthy_idle_after"] is True
            and data["upload_status"]==-8 and data["subsequent_fc_status"]==-5
            and data["plugin_reported_cpu_fallback"] is True, "startup failure ledger contract")
    require(data["physical_tasks"]==[0,4] and len(data["peak_hbm_bytes"])==len(data["baseline_peak_hbm_bytes"])==2
            and all(integer(n) for n in data["peak_hbm_bytes"]+data["baseline_peak_hbm_bytes"])
            and data["peak_hbm_bytes"][0]==data["baseline_peak_hbm_bytes"][0]==0
            and 2304<<20 <= data["peak_hbm_bytes"][1]<data["baseline_peak_hbm_bytes"][1],
            "startup failure physical window")
    return data


def public_summary(path, arena_mib=2688):
    require(arena_mib in ARENA_PROFILES, "arena has no W15 public profile")
    evidence = path.read_bytes()
    arms = guarded(path)
    require(path.read_bytes()==evidence, "guarded receipt changed during verification")
    raw = json.loads(evidence)
    require(raw["clock"]=="monotonic_ns" and raw["sample_fields"][:4]==["state","error","resets","hbm_bytes"],
            "device sampler format changed")
    require(tuple(arm["arm"] for arm in arms)==ORDER, "expected complete W15 ABBA window")
    initial = arms[0]
    require(bool(initial["shared_assets"]) and all(
        arm[key]==initial[key] for arm in arms for key in ("shared_assets","qcache_key","versions")
    ), "model, QCache or framework identity changed across the four arms")
    summaries = summarize(arms)
    for case, arm, row in zip(raw["cases"],arms,summaries,strict=True):
        verify_window(case)
        verify_arena(case,arm,arena_mib)
        require(arm["versions"][1].get("vllm-cpu", "").split("+",1)[0]=="0.25.1" and arm["local_model"] and
                bool(arm["shared_assets"]), "matched service or local asset contract")
        log = case["logs"]["server.log"]
        require(not re.search(r"w8a16 apply fallback|w8a16 weight prep failed|qcache identity unavailable|"
                              r"K2RT_W8 close_error|k200_mlpfusion\] fallback",log), "offload fallback or close error")
        shutdown = verify_retirement(arm,log,json.loads(case["logs"]["vllm15_retirement.json"]))
        ipc = arm["cleanup"]["ipc"]
        warnings = {}
        for value,kind in ipc["tracker_warnings"]:
            require(kind in ("semaphore","shared_memory") and kind not in warnings and int(value)>0,"resource tracker warning syntax")
            warnings[kind] = int(value)
        row["ipc"] = dict(observed_shared_memory_names=ipc["observed_owned_shm"],
                          remaining_owned_names=len(ipc["remaining_owned_shm"]),
                          unattributed_new_names=len(ipc["new_unattributed_shm"]),tracker_warnings=warnings)
        row["retirement"] = {name:value for name,value in shutdown.items() if name!="arm"}
        if "resident_scratch" in row:
            scratch = arm["resident_scratch"]
            row["resident_scratch"] = {key:scratch[key] for key in ("hits","misses","peak_bytes","owner_close_observed")}
        if arena_mib==2492:
            row["compared_to_last_control"] = check_groups(arms[-1]["requests"],arm["requests"])
    output = dict(schema=1,profile=ARENA_PROFILES[arena_mib],context_limit=512,timing_source="client monotonic clock",
                  receipt_sha256=sha256(evidence).hexdigest(),arms=summaries)
    verify_public(output,arena_mib)
    return output


def integer(value):
    return type(value) is int and value>=0


def check_distribution(item):
    if item is None:
        return
    order = ("min","median","p95","max")
    require(set(item)==set(order), "timing distribution inventory")
    values = [item[k] for k in order]
    require(all(type(t) in (int,float) and isfinite(t) and t>0 for t in values) and values==sorted(values),
            "timing distribution bounds")


def check_comparison(rows):
    require(len(rows)==len(WORKLOAD),"comparison group count")
    summary = {}
    for row, expected in zip(rows,WORKLOAD,strict=True):
        require(set(row)=={"group","choices","http_requests","tokens","first_difference_counts","complete_sequence_multiset_equal",
                           "equal_in_first_token_order"} and (row["group"],row["choices"],row["http_requests"],row["tokens"])==expected,
                "comparison metadata")
        counts = row["first_difference_counts"]
        require(sum(counts.values())==row["choices"] and all(integer(n) and n>0 for n in counts.values()) and
                all(k=="equal" or (k.isascii() and k.isdecimal() and int(k)<row["tokens"]//row["choices"]) for k in counts),
                "first difference distribution")
        require(all(type(row[k]) is bool for k in ("complete_sequence_multiset_equal","equal_in_first_token_order")) and
                (not row["equal_in_first_token_order"] or row["complete_sequence_multiset_equal"]), "sequence relation")
        summary[row["group"]] = row["choices"]-counts.get("equal",0)
    return summary


def verify_public(data, arena_mib=None):
    require(set(data)=={"schema","profile","context_limit","timing_source","receipt_sha256","arms"} and data["schema"]==1 and
            data["profile"] in ARENA_PROFILES.values() and data["context_limit"]==512 and data["timing_source"]=="client monotonic clock" and
            re.fullmatch("[0-9a-f]{64}",data["receipt_sha256"]), "public aggregate contract")
    if arena_mib is None:
        arena_mib = next(size for size, profile in ARENA_PROFILES.items() if profile==data["profile"])
    require(ARENA_PROFILES.get(arena_mib)==data["profile"],"public aggregate arena profile mismatch")
    arms = data["arms"]
    require(tuple(row["arm"] for row in arms)==ORDER,"ABBA order")
    details = []
    for i,row in enumerate(arms):
        candidate = row["arm"]=="reuse"
        fields = {"arm","verified_sse","requests","compared_to_first","ready_ns","physical_tasks","peak_hbm_bytes",
                  "arena_mib","local_model","ipc","retirement"}
        if candidate:
            fields.add("resident_scratch")
        if i>=2:
            fields.add("compared_to_same_provider_first")
        if arena_mib==2492:
            fields.add("compared_to_last_control")
        require(set(row)==fields and row["verified_sse"]==sum(w[2] for w in WORKLOAD) and row["local_model"] is True and
                integer(row["ready_ns"]) and row["ready_ns"]>0, "public arm fields")
        require(len(row["physical_tasks"])==len(row["peak_hbm_bytes"])==2 and
                all(integer(n) for n in row["physical_tasks"]+row["peak_hbm_bytes"]) and
                row["physical_tasks"][0]==row["peak_hbm_bytes"][0]==0 and
                min(row["physical_tasks"][1],row["peak_hbm_bytes"][1])>0,"public physical route")
        ipc = row["ipc"]
        require(set(ipc)=={"observed_shared_memory_names","remaining_owned_names","unattributed_new_names","tracker_warnings"} and
                all(integer(ipc[k]) for k in ("observed_shared_memory_names","unattributed_new_names")) and ipc["remaining_owned_names"]==0 and
                set(ipc["tracker_warnings"]) <= {"semaphore","shared_memory"} and
                all(integer(n) and n>0 for n in ipc["tracker_warnings"].values()), "public IPC audit")
        shutdown = row["retirement"]
        keys = {"worker_retired","worker_hook","shutdown_timeout_s"}
        require(set(shutdown)==keys | ({"weight_scales"} if candidate else set()) and
                shutdown["worker_retired"] is candidate and shutdown["worker_hook"] is candidate and
                shutdown["shutdown_timeout_s"]==15 and row["arena_mib"]==(arena_mib if candidate else None),
                "public worker retirement or arena budget")
        if candidate:
            require(row["peak_hbm_bytes"][1]>=arena_mib<<20,"physical peak cannot be smaller than the retained arena")
        if candidate:
            fixed = shutdown["weight_scales"]
            require(set(fixed)=={"h2d_bytes","peak_bytes","live_at_close_bytes"} and all(integer(n) for n in fixed.values()) and
                    0<fixed["live_at_close_bytes"]<=fixed["peak_bytes"]<=fixed["h2d_bytes"], "public scale counters")
            scratch = row["resident_scratch"]
            require(set(scratch)=={"hits","misses","peak_bytes","owner_close_observed"} and scratch["owner_close_observed"] is True and
                    all(integer(scratch[k]) and scratch[k]>0 for k in ("hits","misses","peak_bytes")) and
                    scratch["peak_bytes"]<=24<<20, "public scratch counters")
        for req, plan in zip(row["requests"],WORKLOAD,strict=True):
            require(set(req)=={"group","wall_ns","tokens","tokens_per_second","ttft_ns","tpot_ns","request_wall_ns"} and
                    (req["group"],req["tokens"])==(plan[0],plan[3]) and integer(req["wall_ns"]) and req["wall_ns"]>0 and
                    req["tokens_per_second"]==1e9*req["tokens"]/req["wall_ns"], "public request timing")
            for clock in ("ttft_ns","tpot_ns","request_wall_ns"):
                check_distribution(req[clock])
        changes = check_comparison(row["compared_to_first"])
        repeated = check_comparison(row["compared_to_same_provider_first"]) if i>=2 else None
        if i==0:
            require(not any(changes.values()),"self comparison diverges")
        detail = dict(arm=row["arm"],throughput={r["group"]:r["tokens_per_second"] for r in row["requests"]},
                      different_indices_from_first=changes,different_indices_same_provider=repeated)
        if arena_mib==2492:
            last = row["compared_to_last_control"]
            last_changes = check_comparison(last)
            require((i!=3 or not any(last_changes.values())) and
                    (i!=0 or last==arms[-1]["compared_to_first"]), "last control anchor disagrees")
            detail["different_indices_from_last_control"] = last_changes
        details.append(detail)
    return details


def main():
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--receipt",type=Path,help="private guarded receipt; emit only publishable aggregates")
    modes.add_argument("--failed-startup",type=Path,help="private guarded startup-failure receipt")
    modes.add_argument("--recorded",type=Path,help="public aggregate; recheck its contract and calculations")
    cli.add_argument("--arena-mib",type=int,choices=(2304,*ARENA_PROFILES),
                     help="required arena profile for raw verification (default 2688); optionally bind recorded verification")
    args = cli.parse_args()
    if args.receipt:
        result = public_summary(args.receipt,args.arena_mib or 2688)
    elif args.failed_startup:
        if args.arena_mib not in (None,2304):
            cli.error("the startup failure profile binds the 2304 MiB arena")
        result = failed_startup_summary(args.failed_startup)
    else:
        data = load(args.recorded)
        verify = verify_failed_public if data["profile"]==FAILURE_PROFILE else verify_public
        result = verify(data,args.arena_mib)
    print(json.dumps(result,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
