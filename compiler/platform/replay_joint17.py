# SPDX-License-Identifier: Apache-2.0
"""Recompute the SDK placement and the separately executed 13-request wave."""

from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import re

from joint17 import ORDERS, choose, require
from verify_workloads17 import audit_stats


SHA = re.compile("[0-9a-f]{64}")


def wave(key, data, count):
    require(len(data["input_sha256"]) == len(set(data["input_sha256"])) == len(data["reference_sha256"]) == count
            and all(SHA.fullmatch(pin) for pin in data["input_sha256"]+data["reference_sha256"]), "joint wave inputs")
    physical = [0, 0]
    metrics = []
    last = 0
    for arm in data["arms"]:
        requests, route = arm["requests"], arm["route"]
        owners = [0, 1] if route == "replicas" else [0]
        require(arm["domains"] == owners and [request["index"] for request in requests] == list(range(count))
                and last < arm["begin_ns"] < arm["end_ns"], "joint schedule inventory")
        last = arm["end_ns"]
        require(all(request["pd"] in owners and arm["begin_ns"] <= request["begin"] < request["graph_begin"]
                    < request["graph_end"] < request["end"] <= arm["end_ns"] and SHA.fullmatch(request["output"])
                    and 0 <= request["max_normalized_error"] <= 1 for request in requests), "joint clock or FP32")
        counts = []
        for index, pd in enumerate(owners):
            active = sorted((r for r in requests if r["pd"] == pd), key=lambda row: row["begin"])
            require(active and all(a["end"] <= b["begin"] for a,b in zip(active,active[1:])), "joint owner timeline")
            counts.append(len(active))
            placement = f"pd{pd}" if route == "replicas" else route
            loaded = arm["loaded"][index]
            audit_stats(loaded, loaded, key, placement, 0)
            audit_stats(arm["after"][index], loaded, key, placement, len(active)+1)
            audit_stats(arm["retired"][index], loaded, key, placement, len(active)+1, True)
        driver_calls = [sum(owner["pd"][p]["waits"] for owner in arm["retired"]) for p in (0, 1)]
        require(driver_calls == arm["graph_calls_by_pd"], "joint completed graph census")
        for pd, delta in enumerate(driver_calls):
            physical[pd] += delta
        overlap = sum(max(0, min(a["end"], b["end"])-max(a["begin"], b["begin"]))
                      for a in requests if a["pd"] == 0 for b in requests if b["pd"] == 1)
        metrics.append(dict(route=route, warm_wave_ns=arm["end_ns"]-arm["begin_ns"], assigned_by_owner=counts,
                            host_api_overlap_ns=overlap, full_arm_ns=arm["setup_through_teardown_ns"]))
    return physical, metrics


def replay(document):
    key = document["key"]
    require(document["schema"] == 1 and key["backend"] == "sdk" and document["safe_drain"] is True
            and all(SHA.fullmatch(value) for value in document["source"].values()), "joint provenance")
    tune, hold = (document[name] for name in ("calibration", "holdout"))
    require(not set(tune["input_sha256"]).intersection(hold["input_sha256"]), "joint holdout overlap")
    require(tuple(arm["route"] for arm in tune["arms"]) == ORDERS, "joint sequence")
    route = choose(key, tune["arms"], 16, document["source"]["calibration"])["route"]
    require(route == document["selected"] and [arm["route"] for arm in hold["arms"]] == [route, "pd0"],
            "joint measured choice changed")
    tuning_calls, calibrations = wave(key, tune, 16)
    holdout_calls, tests = wave(key, hold, 13)
    for a, b in ((0, 5), (1, 4), (2, 3)):
        require([r["output"] for r in tune["arms"][a]["requests"]] ==
                [r["output"] for r in tune["arms"][b]["requests"]], "joint route repeatability")
    physical = [13*(a+b) for a,b in zip(tuning_calls, holdout_calls, strict=True)]
    require(physical == document["physical_queues"], "joint physical completion")
    percent = 100*(1-tests[0]["warm_wave_ns"]/tests[1]["warm_wave_ns"])
    return dict(selected=route, calibration=calibrations, holdout=tests,
                holdout_wave_reduction_percent=percent, physical_queues=physical)


def self_test(data):
    controls = (
        (("selected",), "rows", "choice"),
        (("safe_drain",), False, "provenance"),
        (("physical_queues", 0), 0, "physical completion"),
        (("holdout", "arms", 0, "requests", 0, "pd"), 7, "clock or FP32"),
        (("holdout", "input_sha256", 0), data["calibration"]["input_sha256"][0], "overlap"),
    )
    for path, change, message in controls:
        altered = deepcopy(data)
        entry = altered
        for field in path[:-1]:
            entry = entry[field]
        entry[path[-1]] = change
        try:
            replay(altered)
        except ValueError as error:
            require(message in str(error), "joint control rejected by an unrelated gate")
        else:
            raise ValueError(f"joint replay accepted the {message} negative control")
    return len(controls)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path, nargs="?", default=Path(__file__).with_name("fw17-joint-evidence.json"))
    cli.add_argument("--self-test", action="store_true")
    args = cli.parse_args()
    document = json.loads(args.evidence.read_bytes())
    result = replay(document)
    if args.self_test:
        result["negative_controls"] = self_test(document)
    print(json.dumps(result, indent=2))
