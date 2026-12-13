# SPDX-License-Identifier: Apache-2.0
"""Recheck retained split-KV outputs and recompute paired host wall-time statistics."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median


IDENTITY = ("event", "case", "pd", "shape", "visible", "splits", "input_sha256", "image_sha256", "provider_sha256", "mode")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(payload):
    return sha256(payload).hexdigest()


def inspect(path, raw):
    info = json.loads(raw)
    require(info["event"] in ("hpc_split_pass", "hpc_split128_pass") and info["guards"] is True
            and info["sentinel_before_every_trial"] is True, "incomplete split-KV evidence")
    require(digest((path.parent / "reference.f32").read_bytes()) == info["reference_sha256"], "reference SHA")
    samples = info["samples"]
    require(samples and len(samples) % 2 == 0, "missing paired samples")
    require(info["physical_launches"] == 3 * (len(samples) // 2), "physical tasks per trial")
    orders = {"AB": [], "BA": []}
    seen = {}
    for pair, offset in enumerate(range(0, len(samples), 2)):
        first, second = samples[offset:offset + 2]
        order = first["arm"] + second["arm"]
        require(order in orders and first["order"] == second["order"] == order
                and first["pair"] == second["pair"] == pair, "pair ID or actual order")
        previous_end = 0
        for row in (first, second):
            arm, elapsed = row["arm"], row["elapsed_ns"]
            require(type(elapsed) is int and elapsed > 0 and row["start_ns"] >= previous_end,
                    "nonmonotonic paired interval")
            previous_end = row["start_ns"] + elapsed
            filename = f"pair-{pair:03}-{arm}.f32"
            require(row["file"] == filename and digest((path.parent / filename).read_bytes()) == row["sha256"],
                    f"{filename} output SHA")
            require(seen.setdefault(arm, row["sha256"]) == row["sha256"], "same-arm repeated outputs differ")
            counters = row["counters"]
            launches = 1 if arm == "A" else 2
            require(counters["launch_attempts"] == counters["launches"] == launches and counters["waits"] == 1
                    and all(counters[name] == 0 for name in ("h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes",
                                                            "code_d2h_bytes", "allocations", "releases", "bindings")),
                    "timed physical counters changed")
        if pair:
            baseline, candidate = (first, second) if order == "AB" else (second, first)
            orders[order].append((baseline["elapsed_ns"], candidate["elapsed_ns"]))
    for order, pairs in orders.items():
        ratios = [a / b for a, b in pairs]
        require(info["warm_ratios_by_order"][order] == ratios, "stored ratio differs from elapsed ns")
        if ratios:
            require(info["median_paired_ratio_by_order"][order] == median(ratios), "stored median differs")
    require(not any(orders.values()) or all(orders.values()), "missing reverse ordering")
    return {name: info[name] for name in IDENTITY}, orders


def summary(paths, repetitions):
    require(type(repetitions) is int and repetitions >= 1000, "at least 1,000 bootstrap replicates")
    groups, processed = {}, set()
    for path in paths:
        raw = path.read_bytes()
        identity, orders = inspect(path, raw)
        sha = digest(raw)
        require(sha not in processed, "duplicate evidence bytes")
        processed.add(sha)
        key = json.dumps(identity, sort_keys=True)
        groups.setdefault(key, []).append(orders)

    rng = Random(261213)
    results = []
    for key, runs in groups.items():
        by_order = {order: [pair for job in runs for pair in job[order]] for order in ("AB", "BA")}
        ratios = {order: [a / b for a, b in pairs] for order, pairs in by_order.items()}
        properties = {order: dict(pairs=len(pairs), baseline_us=median(a for a, _ in pairs) / 1000,
                                  candidate_us=median(b for _, b in pairs) / 1000,
                                  paired_ratio=median(ratios[order])) for order, pairs in by_order.items() if pairs}
        report = dict(identity=json.loads(key), process_reports=len(runs), by_order=properties,
                      medians_by_process=[{order: median(a / b for a, b in pairs) for order, pairs in run.items() if pairs}
                                          for run in runs])
        if all(ratios.values()):
            estimates = []
            for _ in range(repetitions):
                selected = [rng.choice(values) for values in ratios.values() for _ in values]
                estimates.append(median(selected))
            estimates.sort()
            report["pooled_paired_ratio"] = median(ratios["AB"] + ratios["BA"])
            report["stratified_pair_bootstrap_95pct"] = (estimates[repetitions * 25 // 1000],
                                                         estimates[repetitions * 975 // 1000])
            report["interval_scope"] = "conditional on the recorded process intervals and pair orders"
        results.append(report)
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="+")
    parser.add_argument("--replicates", type=int, default=10000)
    args = parser.parse_args()
    print(json.dumps(summary(args.reports, args.replicates), indent=2))


if __name__ == "__main__":
    main()
