"""Recompute archived, distinct read workloads without executing any benchmark."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median

from readband_verify import assess, joint, require

MIB = 1 << 20
ARMS = ("A_pd0only", "B_pd1only", "CC_two_kernels_same_pd0", "XX_two_kernels_pd0_pd1")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def records(lines, kind):
    for line in lines:
        if line.startswith(kind + " "):
            yield dict(re.findall(r"([a-zA-Z0-9_]+)=([^\s]+)", line))


def arms(path):
    lines = path.read_text(encoding="ascii").splitlines()
    cfg = list(records(lines, "ARMS cfg"))[0]
    n = int(cfg["rounds"])
    size = int(cfg["bytes"])
    require(size == 512*MIB and cfg["mode"] == "2" and cfg["nw"] == "8"
            and cfg["launch_config"] == "(4,16)" and n in (8, 16), "historic geometry")
    samples = {}
    for row in records(lines, "SAMPLE"):
        key = int(row["r"]), row["arm"]
        multi = row["arm"] in ARMS[2:]
        require(key not in samples, "duplicate sample")
        wall = float(row["wall_us"])
        require(wall > 0, "positive duration")
        if multi:
            require(row["rc0"] == row["rc1"] == "0", "historic driver status")
            ends = float(row["end0_us"]), float(row["end1_us"])
            require(wall == max(ends), "historic concurrent denominator")
        else:
            require(row["rc"] == "0", "historic driver status")
            ends = (wall,)
        volume = size * len(ends)
        logged = float(row["GBps_agg" if multi else "GBps"])
        require(abs(volume / (wall*1000) - logged) < .006, "logged byte-rate arithmetic")
        samples[key] = wall, ends
    expected = {(r, arm) for r in range(n) for arm in ARMS}
    require(set(samples) == expected, "historical loss of complete rounds")
    checks = Counter()
    for record in records(lines, "VER"):
        r, arm, pd = int(record["r"]), record["tag"], int(record["dev"])
        require((r, arm) in expected and record["bad"] == "0" and record["bytes"] == str(size)
                and record["mode"] == "2" and record["nw"] == "8"
                and record["seen0"] == record["seen1"] == "32" and record["seen2"] == "0",
                "historic output/device evidence")
        checks[r, arm, pd] += 1
    expected_checks = {(r, arm, pd): k
                       for r in range(n) for arm, ds in zip(ARMS, (((0, 1),), ((1, 1),),
                           ((0, 2),), ((0, 1), (1, 1))), strict=True) for pd, k in ds}
    require(dict(checks) == expected_checks, "historical output coverage")
    anchors = defaultdict(list)
    for row in records(lines, "ANCHOR"):
        require(row["rc"] == "0", "anchor status")
        anchors[int(row["r"]), row["arm"], row["pos"]].append(float(row["wall_us"]))
    ratios = []
    for r, arm in sorted(expected):
        pre, post = anchors[r, arm, "pre"], anchors[r, arm, "post"]
        require(len(pre) == len(post) == 3 and min(*pre, *post) > 0, "anchor coverage")
        a, b = median(pre), median(post)
        ratios.append(max(a, b)/min(a, b))
    require(max(ratios) <= 1.15, "historic drift threshold")
    stats = {}
    for arm in ARMS:
        samples_arm = [samples[r, arm] for r in range(n)]
        wall = median(s[0] for s in samples_arm)
        work = size if arm in ARMS[:2] else 2*size
        stats[arm] = {"bytes_per_round": work, "median_wall_us": wall,
                      "low_wall_us": min(x[0] for x in samples_arm),
                      "high_wall_us": max(x[0] for x in samples_arm),
                      "GB_s": work/(wall*1000),
                      "end_hi_over_lo_median": median(max(end)/min(end) for _, end in samples_arm)}
    return {"sha256": digest(path), "rounds_per_arm": n, "verified_outputs": sum(checks.values()),
            "max_anchor_ratio": max(ratios), "arms": stats}


def legacy_shape_controls(min_log, bw_log):
    min_lines = min_log.read_text(encoding="utf-8", errors="replace").splitlines()
    bw_lines = bw_log.read_text(encoding="ascii").splitlines()
    passed = {row["r"]: row for row in records(min_lines, "VER")
              if row["tag"] == "min" and row["bad"] == "0"}
    exposures = []
    for row in records(min_lines, "MINSTEP"):
        if row["bytes"] == str(64*MIB) and row.get("rc") == "0":
            check = passed[row["idx"]]
            require(all(check[k] == row[k] for k in ("dev", "mode", "nw", "bytes")), "short oracle")
            size, wall = int(row["bytes"]), float(row["wall_us"])
            require(abs(size / (wall*1000) - float(row["GBps"])) < .006, "short sample arithmetic")
            exposures.append(dict(device=int(row["dev"]), mode=int(row["mode"]),
                                  bytes=size, wall_us=wall, GB_s=size/(wall*1000)))
    require(len(exposures) == 5, "short observation coverage")
    samples = defaultdict(list)
    cfg = list(records(bw_lines, "BWCFG"))[0]
    require(cfg == {"bytes": str(256*MIB), "reps": "5"}, "shape control")
    for row in records(bw_lines, "BW"):
        require(row["rc"] == "0", "control status")
        samples[row["dev"], row["mode"]].append(float(row["wall_us"]))
    verify = list(records(bw_lines, "VER"))
    require(len(verify) == 40 and all(r["bad"] == "0" for r in verify), "256 MiB oracle")
    require(len(samples) == 8 and all(len(t) == 5 for t in samples.values()), "mode repetitions")
    return {"64MiB_single_observations": exposures,
            "256MiB_mode_medians": [
                {"device": int(pd), "mode": int(mode), "median_wall_us": median(times),
                 "GB_s": 256*MIB/(median(times)*1000)}
                for (pd, mode), times in sorted(samples.items())],
            "min_log_sha256": digest(min_log), "256MiB_log_sha256": digest(bw_log)}


def nonwait_analysis(summary):
    scoped = summary["steady"]
    segments = sorted((w["start_ns"][j] + w["submit_ns"][j],
                       w["start_ns"][j] + w["through_wait_ns"][j])
                      for w in summary["workers"].values() for j in range(1, 6))
    wait_union = 0
    right = 0
    for start, end in segments:
        wait_union += max(0, end-max(right, start))
        right = max(right, end)
    return {"logical_bytes": scoped["logical_input_bytes"], "wall_ns": scoped["wall_ns"],
            "GB_s": scoped["GB_s"], "wait_union_ns": wait_union,
            "outside_all_waits_ns": scoped["wall_ns"]-wait_union,
            "outside_all_waits_pct": 100*(scoped["wall_ns"]-wait_union)/scoped["wall_ns"],
            "wait_union_only_GB_s": scoped["logical_input_bytes"]/wait_union,
            "aggregate_submit_ns_across_workers": sum(sum(w["submit_ns"][1:]) for w in summary["workers"].values()),
            "first_GB_s": summary["first"]["GB_s"]}


def audit(fleet, archive):
    baseline = fleet.parents[1] / "src/tensor/readband/bench.cpp"
    binary = fleet / "reduce-bin/k2rt-fc"
    hashes = (fleet / "reduce-bin/hashes.log").read_text(encoding="ascii")
    require(digest(baseline) == hashes.splitlines()[0].split()[0]
            and digest(binary) == hashes.splitlines()[1].split()[0], "archived baseline identity")
    rows = {"archived_source_sha256": digest(baseline), "binary_sha256": digest(binary)}
    for label, profile in (("reduce-medium-01","medium"), ("reduce-large-01","large")):
        rows[label] = {}
        for pd in (0, 1):
            worker = assess(profile, pd, fleet/label/f"pd{pd}")
            rows[label][str(pd)] = nonwait_analysis({
                "workers": {pd: worker}, "steady": worker["steady"], "first": worker["first"]})
    for label, order in (("reduce-ab-01","01"), ("reduce-ba-01","10")):
        rows[label] = {rank:nonwait_analysis(joint(fleet/label/f"ranks-{rank}", rank))
                       for rank in ("0", "1", order)}
    logs = archive / "logs"
    old = [arms(logs/name) for name in ("arms_512MiB_m2.log", "arms_512MiB_m2_run2.log")]
    old_same_size = legacy_shape_controls(logs/"min.log", logs/"bw_256MiB.log")
    asm=(logs/"hbmread.asm").read_text(encoding="ascii")
    require(all(token in asm for token in ("l2_mov_cfg", "l2_mov", "ld_sd", "l_gm2lm", "s_lm2gm")),
            "historical instruction forms")
    # The delayed wait remainder includes device work and queue/driver/host time.
    cross_workload = {}
    for current, date, old_arm in ((rows["reduce-large-01"]["0"], 0, ARMS[0]),
                                   (rows["reduce-large-01"]["1"], 0, ARMS[1]),
                                   (rows["reduce-ab-01"]["01"], 0, ARMS[3]),
                                   (rows["reduce-ba-01"]["10"], 1, ARMS[3])):
        old_rate = old[date]["arms"][old_arm]["GB_s"]
        projected_duration = current["logical_bytes"] / old_rate
        observed_gap = current["wall_ns"] - projected_duration
        cross_workload[f"{date}-{old_arm}"] = {
            "old_GB_s_cross_workload_reference": old_rate,
            "difference_ns_if_old_rate_were_possible_on_row_sum": observed_gap,
            "observable_nonwait_ns": current["outside_all_waits_ns"],
            "unexplained_by_nonwait_ns_at_old_rate": current["wait_union_ns"]-projected_duration,
            "nonwait_pct_of_counterfactual_gap": current["outside_all_waits_ns"]/observed_gap*100,
        }
    return {"no_device_execution": True, "current_xdnn_row_sum": rows,
            "historical_findmax_512MiB": old, "historical_controls": old_same_size,
            "historic_disassembly_sha256": digest(logs/"hbmread.asm"),
            "historic_target_identity_limit": "disassembly/host logs retained; no current device identity or HBM counter",
            "cross_workload_timing_arithmetic_only": cross_workload}


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("fleet_device_evidence", type=Path)
    p.add_argument("historical_archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    result = audit(args.fleet_device_evidence, args.historical_archive)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
