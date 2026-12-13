# SPDX-License-Identifier: Apache-2.0
"""Validate the published M1 exact/split trial inventory and recompute its statistics."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median

from .evidence import canonical, ishash, require


SCHEMA = "k2rt.hpc.m1-split.v1"
TIMING = "resident-fp32-first-submit-to-one-terminal-wait"
PROVIDER = "e4e4f5f7d63aef83858d729a346fea2846990e9ea63da971d17b88ac316d1cc2"
ADMISSION = "bc64a680bba0ed252e2dcd6b5859ebf33905db9aaab64b0fb2f78a033315dd82"
PUBLISHED = "8bb2e2478f371f19619d85cd98a2caeb7684da1803bc1bf04b5dfc34fae9756e"
SEED, RESAMPLES = 261213, 10000
IMAGES = {
    "exact": "f83abea1ad194fc010f0b7c1ecc2c29a7252c67e9fbf9c64ed078c16c6b0ed97",
    "peak": "8d40d0f1a57fed28a53000444b5fb515bd72f90ee29eaad9ef000434c3209722",
    "simd": "df0bab15ac9d7902e36f3ae03affc559c9ff8e90e8f914cbe82ad51d09853b3b",
}
INPUTS = {
    "q": {
        "shape": [1, 64, 3, 5], "arena_bytes": 18944,
        "source_sha256": "59e0e5ee496fdb778bdbdfbf79dfcc7c9bf93470a7de40660588327bb3bc3ed6",
        "codes": "51f9fef57255807e692253696538333509adafb010a2cb38c624d44436e601cb",
        "status": "35186030c2376621d62deeabe7d8778cd21f0bf9ce42c3790946b02209367e41",
        "peak": "8570b1591d3700c86d7dfc909fcc2f209e36f958ce60a3c5913c82cf157bf15b",
    },
    "down": {
        "shape": [1, 192, 3, 3], "arena_bytes": 54016,
        "source_sha256": "f14a9af6e4bb106c423b1d512cf491b0a39e324d3765a372488c90d1d2c40956",
        "codes": "002dd0ad37b3e9992bc2374ac53d39bf7c60dc47e155f6a613195f4906fd6a4b",
        "status": "0c87567336a7e530c22a00c646573b050a8799816ee29625314754b612ef1d1f",
        "peak": "159ba4377e6410e2c3dd3b163356463eaee95c30766c14b6f52196853c4eaa00",
    },
}
PHASES = {"pilot": (4, (0,)), "confirmation": (24, (0, 1))}
NO_ACTIVITY = ("h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes", "code_d2h_bytes", "allocations", "releases", "bindings")
COUNTERS = (*NO_ACTIVITY, "launches", "launch_attempts", "waits", "launch_ns", "wait_ns")


def design(pairs):
    for pair in range(-1, pairs):
        order = "AB" if pair < 0 or pair % 2 == 0 else "BA"
        arms = ("exact", "split") if order == "AB" else ("split", "exact")
        for pos, arm in enumerate(arms):
            yield pair, order, pos, arm


def summary(groups, times):
    ratios = {order: [exact / split for exact, split in values] for order, values in groups.items()}
    rng = Random(SEED)
    distribution = sorted(median([rng.choice(values) for values in ratios.values() for _ in values]) for _ in range(RESAMPLES))
    return dict(paired_medians={order: median(items) for order, items in ratios.items()},
                elapsed_median_ns={arm: median(items) for arm, items in times.items()},
                stratified_pair_bootstrap_95pct=[distribution[250], distribution[9750]])


def validate_case(row, phase):
    fields = {"id", "projection", "pd", "pairs", "source_sha256", "shape", "arena_bytes", "sampled_active_bytes", "queue_launches",
              "physical_launches", "readback_count", "trials"}
    require(set(row) == fields, "M1 split case fields")
    label, pd = row["projection"], row["pd"]
    require(label in INPUTS and type(pd) is int and pd in PHASES[phase][1] and row["id"] == f"{phase}/{label}-pd{pd}",
            "M1 split case identity")
    item = INPUTS[label]
    require((row["shape"], row["source_sha256"], row["arena_bytes"]) == (item["shape"], item["source_sha256"], item["arena_bytes"]),
            "M1 split geometry or FP32 input identity")
    pairs = PHASES[phase][0]
    overall = 3 * (1 + pairs)
    require(row["pairs"] == pairs and row["queue_launches"] == [overall if index == pd else 0 for index in (0, 1)]
            and row["physical_launches"] == overall and row["readback_count"] == 5 * (1 + pairs), "M1 split physical inventory")
    hbm = row["sampled_active_bytes"]
    require(type(hbm) is int and (hbm == 0 or hbm >= row["arena_bytes"]) and hbm % 131072 == 0, "M1 split sampled HBM bytes")
    prior, readback_count, launches = -1, 0, 0
    exact, split = "exact", "split"
    pairs_by_order = {"AB": [], "BA": []}
    durations = {exact: [], split: []}
    pair_runs = {}
    columns = {"pair", "order", "position", "arm", "start_ns", "stop_ns", "elapsed_ns", "counters", "readbacks"}
    for (pair, order, position, arm), trial in zip(design(pairs), row["trials"], strict=True):
        require(set(trial) == columns and (trial["pair"], trial["order"], trial["position"], trial["arm"]) == (pair, order, position, arm),
                "M1 split trial inventory or order")
        begin, end, elapsed = (trial[key] for key in ("start_ns", "stop_ns", "elapsed_ns"))
        require(all(type(x) is int for x in (begin, end, elapsed)) and (prior >= 0 or begin == 0)
                and prior < begin < end and elapsed == end - begin, "M1 split monotonic trial interval")
        prior = end
        counters = trial["counters"]
        n = 1 if arm == exact else 2
        require(set(counters) == set(COUNTERS) and all(type(x) is int and x >= 0 for x in counters.values())
                and counters["launches"] == counters["launch_attempts"] == n and counters["waits"] == 1
                and all(counters[key] == 0 for key in NO_ACTIVITY), "M1 split timed counters")
        readbacks = {key: item[key] for key in (("codes", "status") if arm == exact else ("codes", "status", "peak"))}
        require(trial["readbacks"] == readbacks, "M1 split readback hash")
        readback_count += len(readbacks)
        launches += n
        if pair >= 0:
            durations[arm].append(elapsed)
            pair_runs[arm] = elapsed
            if position == 1:
                pairs_by_order[order].append((pair_runs[exact], pair_runs[split]))
                pair_runs.clear()
    require(launches == row["physical_launches"] and readback_count == row["readback_count"] and not pair_runs
            and all(len(values) == pairs // 2 for values in pairs_by_order.values()), "M1 split totals or incomplete pairs")
    result = summary(pairs_by_order, durations)
    require(min(result["paired_medians"].values()) > 1.05 and (phase != "confirmation" or result["stratified_pair_bootstrap_95pct"][0] > 1),
            "M1 split component screen or confirmation gate")
    return result


def verify(ledger, *, published=True):
    keys = {"schema", "timing", "provider_sha256", "admission_sha256", "images", "windows", "totals"}
    require(set(ledger) == keys and ledger["schema"] == SCHEMA and ledger["timing"] == TIMING
            and ledger["provider_sha256"] == PROVIDER and ledger["admission_sha256"] == ADMISSION and ledger["images"] == IMAGES,
            "M1 split public header")
    if published:
        require(sha256(canonical(ledger).encode("ascii")).hexdigest() == PUBLISHED, "M1 split published canonical identity")
    result, totals = {}, dict(cases=0, trials=0, physical_launches=0, readbacks=0)
    require([window["phase"] for window in ledger["windows"]] == list(PHASES), "M1 split phase inventory")
    for window in ledger["windows"]:
        phase = window["phase"]
        require(set(window) == {"phase", "receipt_sha256", "manifest_sha256", "cases"}
                and all(ishash(window[key]) for key in ("receipt_sha256", "manifest_sha256")), "M1 split window source binding")
        choices = [(row["projection"], row["pd"]) for row in window["cases"]]
        expected = [(name, pd) for name in INPUTS for pd in PHASES[phase][1]]
        require(choices == expected, "M1 split projection/domain inventory")
        for row in window["cases"]:
            result[row["id"]] = validate_case(row, phase)
            totals["cases"] += 1
            totals["trials"] += len(row["trials"])
            totals["physical_launches"] += row["physical_launches"]
            totals["readbacks"] += row["readback_count"]
    require(totals == ledger["totals"] == {"cases": 6, "trials": 220, "physical_launches": 330, "readbacks": 550}, "M1 split public totals")
    return dict(stats=result, totals=totals)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("ledger", type=Path)
    args = cli.parse_args()
    print(json.dumps(verify(json.loads(args.ledger.read_bytes())), indent=2))
