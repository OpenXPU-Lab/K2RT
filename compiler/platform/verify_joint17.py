# SPDX-License-Identifier: Apache-2.0
"""Replay the exact data, dynamic owner assignments and policy of a joint wave trial."""

import json
import math
from pathlib import Path
import sys

from joint17 import ORDERS, choose
from routes import digest, require
from verify_workloads17 import audit_stats, raw_rows


def payload(folder, expected, row, width):
    output = raw_rows(folder, row["output"], width)
    error = [abs(a-b) for a, b in zip(output, expected, strict=True)]
    ratios = [diff/(1e-4+1e-4*abs(y)) for diff, y in zip(error, expected, strict=True)]
    require(all(math.isfinite(ratio) and ratio <= 1 for ratio in ratios)
            and max(error) == row["max_abs"] and math.isclose(max(ratios), row["max_normalized_error"], rel_tol=1e-12),
            "independent joint FP32 validation")


def witness(folder, key, wave):
    width = math.prod(key["shape"])
    refs = wave["reference_sha256"]
    expected = [raw_rows(folder/f"ref{i:02}.f32", pin, width) for i, pin in enumerate(refs)]
    inputs = wave["input_sha256"]
    require(len(set(inputs)) == len(inputs) == len(refs), "independent input census")
    for i, pin in enumerate(inputs):
        x = raw_rows(folder/f"x{i:02}.f32", pin, width)
        require(all(map(math.isfinite, x)), "non-finite joint input")
    physical = [0, 0]
    reports = []
    previous = 0
    for index, arm in enumerate(wave["arms"]):
        path = folder/f"arm{index}"
        route = arm["route"]
        lanes = (0, 1) if route == "replicas" else (0,)
        require(list(lanes) == arm["domains"] and previous < arm["begin_ns"] < arm["end_ns"], "joint arm window")
        previous = arm["end_ns"]
        requests = arm["requests"]
        require([r["index"] for r in requests] == list(range(len(expected)))
                and all(r["pd"] in lanes and
                        arm["begin_ns"] <= r["begin"] < r["graph_begin"] < r["graph_end"] < r["end"] <= arm["end_ns"]
                        for r in requests), "joint dispatch order or clock")
        count = {str(pd): sum(r["pd"] == pd for r in requests) for pd in lanes}
        require(count == arm["scheduled_by_pd"] and all(count.values()), "joint assignment accounting")
        for j, pd in enumerate(lanes):
            placement = f"pd{pd}" if route == "replicas" else route
            state = arm["loaded"][j]
            audit_stats(state, state, key, placement, 0)
            audit_stats(arm["after"][j], state, key, placement, count[str(pd)]+1)
            audit_stats(arm["retired"][j], state, key, placement, count[str(pd)]+1, True)
            same_lane = sorted((r for r in requests if r["pd"] == pd), key=lambda r: r["begin"])
            require(all(a["end"] <= b["begin"] for a,b in zip(same_lane, same_lane[1:])), "overlapping owner calls")
            payload(path/f"warm{pd}.f32", expected[pd], arm["warm"][j], width)
        for i, row in enumerate(requests):
            payload(path/f"y{i:02}.f32", expected[i], row, width)
        counts = [sum(state["pd"][pd]["waits"] for state in arm["retired"]) for pd in (0, 1)]
        require(counts == arm["graph_calls_by_pd"], "joint physical graph claim")
        for pd, n in enumerate(counts):
            physical[pd] += n
        overlap = sum(max(0, min(a["end"], b["end"])-max(a["begin"], b["begin"]))
                      for a in requests if a["pd"] == 0 for b in requests if b["pd"] == 1)
        reports.append(dict(route=route, wall_ns=arm["end_ns"]-arm["begin_ns"],
                            setup_through_teardown_ns=arm["setup_through_teardown_ns"],
                            completed_by_owner=count, host_api_overlap_ns=overlap))
    return physical, reports


def verify(folder):
    path = folder/"fixture"/"key.json"
    key = json.loads(path.read_bytes())
    fixture_sha = digest(path.read_bytes())
    key["budget"]["pd1"] = {name: list(reversed(value)) if isinstance(value, list) else value
                            for name, value in key["budget"]["pd0"].items()}
    raw_cal = (folder/"calibration"/"arms.json").read_bytes()
    cal = json.loads(raw_cal)
    raw = json.loads((folder/"joint.json").read_bytes())
    hold = raw["holdout"]
    proof = digest(raw_cal)
    require(raw["schema"] == 1 and raw["calibration_sha256"] == proof
            and raw["fixture_key_sha256"] == cal["fixture_key_sha256"] == fixture_sha
            and raw["backend"] == key["backend"], "joint provenance")
    require(len(cal["input_sha256"]) == 16 and len(hold["input_sha256"]) == 13
            and not set(cal["input_sha256"]) & set(hold["input_sha256"]), "joint independent holdout inputs")
    require(tuple(arm["route"] for arm in cal["arms"]) == ORDERS, "joint calibration sequence")
    observed, measured = witness(folder/"calibration", key, cal)
    scope = [(region["input_sha256"], region["reference_sha256"]) for region in (cal, hold)]
    expected = choose(key, cal["arms"], 16, proof, wave_scope=scope)
    require(json.loads(json.dumps(expected)) == raw["decision"] and
            [arm["route"] for arm in hold["arms"]] == [expected["route"], "pd0"], "joint frozen choice")
    for a, b in ((0, 5), (1, 4), (2, 3)):
        require([r["output"] for r in cal["arms"][a]["requests"]] ==
                [r["output"] for r in cal["arms"][b]["requests"]], "joint repeatability")
    final, held = witness(folder/"holdout", key, hold)
    deltas = [a+b for a,b in zip(observed, final, strict=True)]
    require(deltas == raw["graph_calls_by_pd"], "joint complete graph census")
    return dict(placement=expected["route"], calibrated=measured, holdout=held, graph_calls_by_pd=deltas,
                physical_expected=[13*n for n in deltas], calibration_sha256=proof)


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
