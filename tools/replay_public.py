#!/usr/bin/env python3
"""Recalculate K2RT's public measurements. Uses only the bundled JSON files."""

from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parents[1] / "docs/research/public-measurements.json"
DATA_SHA256 = "19f8768b59aade3215cc7e76dc41838eade11ad74e630cdd84fdd9952ec09908"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def nonnegative(value):
    return type(value) is int and value >= 0


def extent(intervals):
    return min(start for start, _ in intervals), max(end for _, end in intervals)


def intersection(intervals):
    return max(0, min(end for _, end in intervals)-max(start for start, _ in intervals))


def fabric_case(case):
    route, direction, size = (case[name] for name in ("path", "direction", "bytes_per_call"))
    channels, workload = case["channels"], case["workload"]
    domains = (0, 1) if direction == "duplex" else (0,) if direction == "01" else (1,)
    lane_set = {(pd, channel) for pd in domains for channel in range(channels)}
    load_domains = {"idle": (), "resident-PD0": (0,), "reload-PD0": (0,), "reload-PD1": (1,), "reload-both": (0, 1)}
    require(route in ("host", "edma", "direct") and direction in ("01", "10", "duplex") and 1 <= channels <= 4 and
            nonnegative(size) and size > 0 and size % (4 if route == "host" else 4096) == 0 and
            case["confirmed_outputs"] == len(lane_set), "invalid fabric packet or output coverage")
    load = {pd: (start, stop) for pd, start, stop in case["compute"]}
    require(tuple(load) == load_domains[workload] and len(load) == len(case["compute"]) and
            all(nonnegative(start) and nonnegative(stop) and start < stop for start, stop in load.values()) and
            case["compute_tasks"] == [33 if pd in load else 0 for pd in range(2)], "compute match or physical task count")
    samples, previous = [], -1
    for calls, direct_acks, checked in case["rounds"]:
        require(len(calls) == len(lane_set) and {(c[0], c[1]) for c in calls} == lane_set and
                direct_acks == (len(calls) if route == "direct" else 0), "fabric lanes or driver evidence count")
        for _, _, begin, end, to_host, from_host in calls:
            require(all(nonnegative(t) for t in (begin, end, to_host, from_host)) and previous < begin < end and
                    (0 < to_host and 0 < from_host and to_host+from_host <= end-begin if route == "host"
                     else to_host == from_host == 0), "fabric clock order or relay legs")
        starts_ends = [tuple(c[2:4]) for c in calls]
        start, end = extent(starts_ends)
        require(nonnegative(checked) and end <= checked, "readback before completion")
        previous = checked
        wall = end-start
        samples.append(dict(critical_ns=wall, payload_GB_s=len(calls)*size/wall,
                            per_PD_host_overlap_ns={pd: intersection([(start, end), interval]) for pd, interval in load.items()},
                            all_compute_host_overlap_ns=intersection([(start, end), *load.values()]) if load else 0))
    require(samples, "empty fabric case")
    return dict(path=route, direction=direction, bytes_per_call=size, channels=channels, workload=workload,
                rounds=len(samples), median_payload_GB_s=median(s["payload_GB_s"] for s in samples),
                min_payload_GB_s=min(s["payload_GB_s"] for s in samples), max_payload_GB_s=max(s["payload_GB_s"] for s in samples),
                median_critical_us=median(s["critical_ns"] for s in samples)/1000, samples=samples)


def memory_levels(data):
    layout = data["l1_dump_layout"]
    rows = layout["rows"]
    control = {probe["probe"]: probe for probe in data["l1_observations"]}
    require(len(control) == 14 and layout["segment_bytes"] == rows*layout["row_stride_words"]*4,
            "L1 observation inventory or segment size")
    for a in control.values():
        affected = a["lane_range"]
        require(a["changed"] == (rows*(affected[1]-affected[0]) if affected else 0) and
                0 <= a["zeroed"] <= a["changed"], "L1 changed-word footprint")
    d = control["l1d_512k"]
    d_ref = control["l1d_012k"]
    activation_tile = data["l1d_activation_tile_B"]
    require(d_ref["local_offset_B"] == d_ref["lane_range"][0]//rows*activation_tile and
            control["l1d_480k"]["changed"] == 0, "L1D positive control")
    w = control["l1w_2048k"]
    w_ref = control["l1w_0000k"]
    require(w["equal_to_l1w_zero_write"] and w["zeroed"] == rows*layout["observed_lanes"] and
            control["l1w_2032k"]["changed"] == 0, "L1W wrap witness")
    tail = control["l1e_240k_rb"]
    require(tail["direct_sign_flip_witness"] == rows*layout["b2_witness_lanes"] and tail["changed"] == 0 and
            control["l1e_256k_rb"]["direct_sign_flip_witness"] == tail["direct_sign_flip_witness"], "L1E direct readback")
    e = tail["local_offset_B"]+tail["write_B"]
    require(all(control[label]["local_offset_B"]-control[label]["lane_range"][0]*data["l1e_lane_B"] == e
                for label in ("l1e_256k", "l1e_256k_rb", "l1e_272k")), "L1E wrap agreement")
    allocator = data["allocator"]
    require([row["domain"] for row in allocator] == [0, 1] and all(row["observed_retired_allocation_reuse"] for row in allocator),
            "allocator control inventory")
    local = defaultdict(list)
    domains = []
    for trial in data["local_native_copy"]:
        require(type(trial["domain"]) is int and trial["domain"] in (0, 1), "copy domain")
        require(trial["payload_B"] == 256*1024, "local payload size")
        domains.append(trial["domain"])
        require(sum(row[2] for row in trial["routes"]) == trial["logical_compute_tasks"], "same-PD copy submission count")
        for path, repeat, _, ns in trial["routes"]:
            if repeat:
                local[path].append(trial["payload_B"]/ns)
    require(domains == [0, 0] and len(local) == 5 and all(len(v) == 6 for v in local.values()), "PD0 copy scope")
    return dict(local_copy_domains=sorted(set(domains)), local_copy_trials=len(domains),
                observed_sdnn_L1_alias_B=dict(L1D=d["local_offset_B"]-d["lane_range"][0]//rows*activation_tile,
                                               L1W=w["local_offset_B"]-w_ref["local_offset_B"], L1E=e),
                allocator=allocator, local_256KiB_effective_median_GB_s={path: median(samples) for path, samples in local.items()})


def sdnn_rate(row, launches):
    commands = row["clusters"]*row["slots"]*row["repeats"]*launches
    columns = 16 if row["mode"] == 0 else 32
    return commands, 2*commands*row["m"]*columns*row["k"]/(row["ns"]*1000)


def compute(data):
    sdnn = {}
    for series, rows in data["sdnn"].items():
        sdnn[series] = []
        for a in rows:
            commands, rate = sdnn_rate(a, a["timed_launches"])
            require(commands == a["commands"], "SDNN command count")
            sdnn[series].append(dict(**a, logical_TOPS=rate))
    dual = {}
    for k, rows in data["dual_sdnn"].items():
        grouped = defaultdict(dict)
        for a in rows:
            _, rate = sdnn_rate(a, len(a["domains"])*a["timed_launches_per_pd"])
            require(a["start_skew_ns"]+a["intersection_ns"] <= a["ns"], "SDNN overlap bounds")
            grouped[a["mode"]][a["domains"]] = dict(**a, logical_TOPS=rate)
        dual[k] = {}
        for mode, group in grouped.items():
            joint, = (entry for name, entry in group.items() if len(name) == 2)
            require(set(group) >= {"0", "1"}, "SDNN solo controls")
            dual[k][mode] = dict(solo_PD0_TOPS=group["0"]["logical_TOPS"], solo_PD1_TOPS=group["1"]["logical_TOPS"],
                                 joint_TOPS=joint["logical_TOPS"], host_overlap_fraction=joint["intersection_ns"]/joint["ns"],
                                 solo_sum_over_joint=(group["0"]["ns"]+group["1"]["ns"])/joint["ns"])
    read = []
    for a in data["read_sweep"]:
        rates = [payload/ns for payload, ns in a["samples"]]
        read.append(dict(engine=a["engine"], domains=a["domains"], first_GB_s=rates[0], steady_GB_s=median(rates[1:]) if len(rates)>1 else None))
    vectors = {}
    for a in data["vector_steady"]:
        launches, mode, tiles, ns = (a[k] for k in ("timed_launches", "mode", "tiles", "ns"))
        size = tiles*launches*(4096 if mode == "copy" else 256)
        work = 0 if mode == "copy" else 8*tiles*a["rounds"]*launches
        vectors[mode] = dict(logical_GM_read_plus_write_GB_s=size*(2 if mode == "copy" else 3)/ns, lane_Gop_s=work*8/ns,
                             architectural_local_operand_GB_s=work*96/ns)
    coflow = {}
    for key, runs in data["coflow"].items():
        solo = defaultdict(list)
        for a in runs:
            if len(a["workers"]) == 1:
                role, = a["workers"]
                solo[role].append(a["elapsed_ns_by_worker"][role])
        require(set(solo) == {"dma", "simd", "sdnn"} and all(len(v) == 2 for v in solo.values()), "bracketed solo cases")
        base = {role: median(samples) for role, samples in solo.items()}
        coflow[key] = [dict(workers=a["workers"], solo_sum_over_joint=sum(base[w] for w in a["workers"])/a["critical_ns"],
                            per_worker_time_over_solo={w: a["elapsed_ns_by_worker"][w]/base[w] for w in a["workers"]})
                       for a in runs if len(a["workers"]) > 1]
    placements = {}
    for series, trials in data["placement"].items():
        placements[series] = []
        for trial in trials:
            a, b, c, d = trial["arms"]
            require([arm["placement"] for arm in (a, b, c, d)] == ["main", "workspace", "workspace", "main"], "placement ABBA")
            warm = [median(arm["samples_ns"][1:]) for arm in trial["arms"]]
            decisions = {}
            for n in (1, 4, 64):
                times = [arm["stage_ns"]+arm["samples_ns"][0]+(n-1)*t for arm, t in zip(trial["arms"], warm)]
                decisions[n] = "workspace" if times[1] < times[0] and times[2] < times[3] else "main"
            placements[series].append(dict(domain=trial["domain"], hot_speedup=median((warm[0], warm[3]))/median(warm[1:3]), policy=decisions))
    flows = {}
    for series, rows in data["scaled_flow"].items():
        flows[series] = [dict(shape=a["shape"], ordered_speedup=a["baseline_ns"]/a["ordered_ns"], tree_speedup=a["baseline_ns"]/a["tree_ns"],
                              tree_changed_FP32_words=a["tree_changed_FP32_words"], tree_relative_l2=a["tree_relative_l2"]) for a in rows]
    return dict(sdnn=sdnn, dual_sdnn=dual, read_sweep=read, vectors=vectors, coflow=coflow, placement=placements, scaled_flow=flows)


def calculate(data):
    require(data["schema"] == 1, "unrecognized dataset schema")
    windows = []
    for w in data["fabric"]["windows"]:
        queries = [fabric_case(c) for c in w["cases"]]
        windows.append(dict(series=w["series"], tiers=w["tiers"], cases=queries))
    require(len({w["series"] for w in windows}) == len(windows) == 15 and
            sum(len(w["cases"]) for w in windows) == 110 and sum(c["rounds"] for w in windows for c in w["cases"]) == 303 and
            sum(c["confirmed_outputs"] for w in data["fabric"]["windows"] for c in w["cases"]) == 170, "fabric coverage totals")
    require(data["negative"]["cl_prefetch_timeout"] == dict(attempted_compute_tasks=1, outcome="kernel execution timed out",
                                                             completed_outputs=0, unstarted_cases=5), "retired prefetch outcome")
    return dict(fabric=windows, memory_levels=memory_levels(data["memory_levels"]), compute=compute(data["compute"]),
                negative=data["negative"])


def self_test(data, result):
    # Counterexamples test the arithmetic checks independently of the file hash.
    by_series = {w["series"]: w["cases"] for w in result["fabric"]}
    large = [round(c["median_payload_GB_s"], 2) for c in by_series["128MiB-per-call"]]
    require(large == [62.85, 80.69, 107.53], "128 MiB headline")
    small = {c["path"]: c["median_critical_us"] for c in by_series["route-sweep"] if c["direction"] == "01" and c["bytes_per_call"] == 4096}
    require(small["edma"] < small["host"] < small["direct"], "4 KiB latency counterexample")
    require(any(a["tree_changed_FP32_words"] for a in result["compute"]["scaled_flow"]["thirty-two-replay-batch"]), "precision counterexample")
    source = next(c for w in data["fabric"]["windows"] for c in w["cases"] if c["path"] == "direct" and c["direction"] == "duplex")
    for fault in ("missing driver acknowledgement", "duplicate lane", "inverted interval"):
        sample = deepcopy(source)
        first = sample["rounds"][0]
        if fault == "missing driver acknowledgement":
            first[1] -= 1
        elif fault == "duplicate lane":
            first[0][1] = first[0][0].copy()
        else:
            first[0][0][3] = first[0][0][2] - 1
        try:
            fabric_case(sample)
        except ValueError:
            continue
        raise ValueError("negative control passed: " + fault)


def path_sweep(data):
    """Derive time and conditional increments from both matched input orders."""
    arms = ["lock", "ds", "weight", "both"]
    schedule = [(mode, arm) for mode in (16, 18, 19, 0) for arm in arms]
    result = {}
    for order, expected in (("forward", schedule), ("reverse", schedule[::-1])):
        rows = data["series"][order]
        require([(r["shape"]["mode"], r["arm"]) for r in rows] == expected, "SDNN path order")
        groups = defaultdict(dict)
        for row in rows:
            mode = row["shape"]["mode"]
            require(row["shape"] == dict(mode=mode, clusters=4, m=32, k=1024, slots=2, repeats=256)
                    and row["launches"] == 8 and type(row["elapsed_ns"]) is int and row["elapsed_ns"] > 0,
                    "matched matrix work")
            groups[mode][row["arm"]] = row["elapsed_ns"] / (1000 * row["launches"])
        result[order] = {}
        for mode, values in groups.items():
            increments = {b: values[b]-values[a] for a, b in zip(arms, arms[1:])}
            result[order][mode] = dict(us_per_launch=values, conditional_extra_us=increments)
    return result


def scope_checks(data, paths):
    for name, check, item in (("copy", memory_levels, data["memory_levels"]), ("path", path_sweep, paths)):
        altered = deepcopy(item)
        if name == "copy":
            altered["local_native_copy"][1]["domain"] = 1
        else:
            altered["series"]["reverse"][0]["shape"]["k"] //= 2
        try:
            check(altered)
        except ValueError:
            continue
        raise ValueError("accepted a changed measurement scope")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="also exercise the counterexamples")
    args = parser.parse_args()
    try:
        raw = DATA.read_bytes()
        require(sha256(raw).hexdigest() == DATA_SHA256, "public measurement file SHA-256 differs")
        data = json.loads(raw)
        result = calculate(data)
        path_bytes = DATA.with_name("path-sweep.json").read_bytes()
        require(sha256(path_bytes).hexdigest() == "853a486ab2a4486a86cb0799af68eafbf64bdc926cee2577e4765fec61a63d8c", "path measurement file SHA-256 differs")
        paths = json.loads(path_bytes)
        result["path_sweep"] = path_sweep(paths)
        if args.self_test:
            self_test(data, result)
            scope_checks(data, paths)
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        parser.exit(1, str(exc)+"\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
