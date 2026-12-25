"""Create and review the offline contract for a future same-clock HBM comparison."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re
import statistics


CONTRASTS = {"row-group": ("cyclic", "contig"), "sum-dependency": ("cyclic", "chain")}
ROWS = (4096, 16384, 32768)
HEX64 = re.compile(r"[0-9a-f]{64}")


def ensure(condition, reason):
    if not condition:
        raise ValueError(reason)


def plan(static, rows, comparison, seed, pairs):
    arms = CONTRASTS[comparison]
    ensure(rows in ROWS and pairs >= 8 and pairs % 2 == 0, "balanced pilot requires at least eight pairs")
    order = ["AB", "BA"] * (pairs // 2)
    random.Random(seed).shuffle(order)
    return {
        "rows": rows, "columns": 4096, "contrast": comparison, "seed": seed,
        "images": {arm: static["variants"][f"hbm-{arm}"]["sha256"]["bin"] for arm in arms},
        "single_round_output_sha256": static["hbm_single_output_sha256_by_rows"][str(rows)],
        "traffic_B_per_round": {"logical_input": rows * 16384, "logical_output": rows * 4},
        "packets_per_round": {"input_8192B": rows * 2, "output_64B": rows // 16},
        "rounds_per_arm": 6, "summary_window": "round 2 submit to round 6 wait complete",
        "schedule": [{"pair_id": n, "order": orientation,
                      "arms": list(arms if orientation == "AB" else arms[::-1])}
                     for n, orientation in enumerate(order, 1)],
        "hold": True, "device_execution": False,
    }


def pair_run(record, design, arm):
    ensure(record["status"] == "ok" and record["arm"] == arm and
           record["image_sha256"] == design["images"][arm], "status, arm or image mismatch")
    ensure(record["full_guard_check"] is True and record["same_input_after"] is True and
           record["profile"] is False and record["same_clock_verified"] is True, "guard, profile or clock receipt")
    ensure(record["submitted"] == record["completed"] == 6, "task count mismatch")
    for field in ("input_sha256", "placement_sha256", "clock_receipt_sha256"):
        ensure(HEX64.fullmatch(record[field]) is not None, f"invalid {field}")
    for field in ("core_mhz", "memory_mhz"):
        ensure(type(record[field]) is int and record[field] > 0, "clock is unavailable")
    rounds = record["rounds"]
    ensure(len(rounds) == 6 and all(r["output_sha256"] == design["single_round_output_sha256"] for r in rounds),
           "per-round output digest")
    previous = -1
    for row in rounds:
        start, end = row["submit_ns"], row["wait_complete_ns"]
        ensure(type(start) is int and type(end) is int and 0 <= start < end and start >= previous,
               "invalid monotonic times")
        previous = end
    duration = rounds[-1]["wait_complete_ns"] - rounds[1]["submit_ns"]
    return duration, rounds[-1]["wait_complete_ns"] - rounds[0]["submit_ns"]


def evaluate(design, observations):
    index = {pair["pair_id"]: pair for pair in observations["pairs"]}
    ensure(len(index) == len(observations["pairs"]) == len(design["schedule"]), "pair count or duplicate ID")
    ensure(observations["window_health_restored"] is True and
           HEX64.fullmatch(observations["expected_input_sha256"]) is not None,
           "restoration receipt or independently frozen input")
    records = []
    changes = defaultdict(list)
    run_ids = set()
    window = None
    fields = ("pd_id", "queue_id", "runtime_sha256", "placement_sha256",
              "input_sha256", "core_mhz", "memory_mhz")
    arms = CONTRASTS[design["contrast"]]
    ensure(set(design["images"]) == set(arms), "invalid contrast")
    for item in design["schedule"]:
        observed = index[item["pair_id"]]
        ensure(observed["order"] == item["order"] and len(observed["runs"]) == 2, "pair order mismatch")
        durations = {}
        for tag, run in zip(item["arms"], observed["runs"], strict=True):
            ensure(run["run_id"] and run["run_id"] not in run_ids, "run ID duplicate or missing")
            run_ids.add(run["run_id"])
            current = tuple(run[field] for field in fields)
            if window is None:
                window = current
            ensure(current == window and run["input_sha256"] == observations["expected_input_sha256"] and
                   HEX64.fullmatch(run["runtime_sha256"]) is not None, "placement, inputs, runtime or clocks changed")
            durations[tag] = pair_run(run, design, tag)
        ref_ns, candidate_ns = durations[arms[0]][0], durations[arms[1]][0]
        delta = (ref_ns - candidate_ns) / ref_ns
        changes[item["order"]].append(delta)
        read_bytes = design["traffic_B_per_round"]["logical_input"] * 5
        records.append({"pair_id": item["pair_id"], "order": item["order"], "hot_logical_input_bytes": read_bytes,
                        "hot_ns": {arm: v[0] for arm, v in durations.items()},
                        "whole_ns": {arm: v[1] for arm, v in durations.items()},
                        "hot_logical_input_GB_s": {arm: read_bytes / v[0] for arm, v in durations.items()},
                        "candidate_duration_decrease": delta})
    ensure(len(changes["AB"]) == len(changes["BA"]) >= 4, "unbalanced completed pilot")
    medians = {key: statistics.median(values) for key, values in changes.items()}
    all_deltas = changes["AB"] + changes["BA"]
    faster = None
    for sign, arm in ((1, arms[1]), (-1, arms[0])):
        if all(sign * value >= 0.05 for value in medians.values()) and +                sum(sign * x > 0 for x in all_deltas) * 4 >= len(all_deltas) * 3:
            faster = arm
    return {"median_duration_change_by_order": medians, "faster_arm_at_screen": faster, "pairs": records,
            "physical_hbm_read_bytes": None, "physical_hbm_write_bytes": None, "device_only_ns": None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("plan")
    prepare.add_argument("review", type=Path)
    prepare.add_argument("contrast", choices=CONTRASTS)
    prepare.add_argument("rows", type=int, choices=ROWS)
    prepare.add_argument("--seed", type=int, required=True)
    prepare.add_argument("--pairs", type=int, default=8)
    check = commands.add_parser("evaluate")
    check.add_argument("plan", type=Path)
    check.add_argument("observations", type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        result = plan(json.loads(args.review.read_bytes()), args.rows, args.contrast, args.seed, args.pairs)
    else:
        result = evaluate(json.loads(args.plan.read_bytes()), json.loads(args.observations.read_bytes()))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
