# SPDX-License-Identifier: Apache-2.0
"""Recheck raw outputs, profile-selected executions and both SDK counter streams."""

import json
import math
from pathlib import Path
from statistics import median
import struct
import sys

if __package__:
    from .portfolio_routes import replay
    from .routes import REQUESTS, digest, require
    from .verify_routes import verify_routes
else:
    from portfolio_routes import replay
    from routes import REQUESTS, digest, require
    from verify_routes import verify_routes


WORKLOADS = {1: "cold", 4: "batch", 16: "warm"}


def audit_stats(data, baseline, key, route, count, released=False):
    model = key["budget"][route]
    handles = 0 if released else key["handles"]
    require((data["failed"], data["handles"], data["storages"], data["graphs"], data["nodes"]) ==
            (0, handles, handles, count, count*key["nodes"]) and len(data["pd"]) == 2, "workload graph accounting")
    for index, row in enumerate(data["pd"]):
        active = route == "rows" or route == f"pd{index}"
        clocks = ("pid", "generation", "stream")
        require((row["pd"], row["status"], row["sdk"]) == (index, 0, 0)
                and all(row[name] == baseline["pd"][index][name] and bool(row[name]) == active for name in clocks),
                "workload owner identity")
        require((row["capacity"], row["peak_bytes"], row["granted"]) ==
                (active*key["arena"], model["granted_bytes"][index], active*key["handles"]),
                "workload physical allocation")
        require((row["h2d_bytes"], row["d2h_bytes"], row["waits"], row["launches"]) ==
                (model["weight_h2d_once"][index]+count*model["input_h2d_each"][index],
                 count*model["output_d2h_each"][index], active*count, active*count*key["nodes"]),
                "workload transfer or completion counts")
        if released:
            require(row["free_bytes"] == row["largest_free"] == row["capacity"], "workload drain")


def raw_rows(path, sha, width):
    data = path.read_bytes()
    require(digest(data) == sha and len(data) == width*4, "workload raw output identity")
    return struct.unpack(f"<{width}f", data)


def verify(folder):
    cal = folder/"calibration"
    reviewed = verify_routes(cal)
    proof, key = reviewed["profile_sha256"], json.loads((cal/"key.json").read_bytes())
    raw = json.loads((folder/"workloads.json").read_bytes())
    require(raw["schema"] == 1 and proof == raw["calibration_sha256"]
            and set(raw["workloads"]) == {str(count) for count in WORKLOADS}, "workload/profile provenance")
    width = math.prod(key["shape"])
    references = [raw_rows(cal/f"ref{i}.f32", pin, width) for i, pin in enumerate(key["reference"])]
    total = 0
    reports = {}
    for count, objective in WORKLOADS.items():
        workload = raw["workloads"][str(count)]
        expected = replay(key, cal/"profile.json", proof, objective)
        route = expected["route"]
        alternate = "rows" if route == "pd0" else "pd0"
        require(workload["selection"] == json.loads(json.dumps(expected)) and workload["requests"] == count,
                "workload route did not follow the profile")
        arms = workload["arms"]
        require([arm["route"] for arm in arms] == [route, alternate, alternate, route]
                and all(a["end"] < b["begin"] for a, b in zip(arms, arms[1:])), "workload ABBA")
        results = []
        for index, arm in enumerate(arms):
            placement = arm["route"]
            before, after, released = (arm[name] for name in ("loaded", "after", "released"))
            audit_stats(before, before, key, placement, 0)
            audit_stats(after, before, key, placement, count)
            audit_stats(released, before, key, placement, count, True)
            calls, previous = arm["calls"], arm["begin"]
            require(len(calls) == count, "workload call census")
            for i, call in enumerate(calls):
                sample = i % REQUESTS
                require(call["sample"] == sample and
                        previous <= call["begin"] < call["graph_begin"] < call["graph_end"] < call["end"] < arm["end"],
                        "workload timing boundaries")
                previous = call["end"]
                path = folder/f"n{count:02}-arm{index}"/f"y{i:02}.f32"
                output = raw_rows(path, call["output"], width)
                ref = references[sample]
                errors = [abs(a-b) for a, b in zip(output, ref, strict=True)]
                require(all(math.isfinite(error) and error <= 1e-4+1e-4*abs(target)
                            for error, target in zip(errors, ref, strict=True)), "workload raw FP32 tolerance")
                ratio = max(error/(1e-4+1e-4*abs(target)) for error, target in zip(errors, ref, strict=True))
                require(max(errors) == call["max_abs"] and
                        math.isclose(ratio, call["max_normalized_error"], rel_tol=1e-12), "workload raw error claim")
                total += width
            results.append(dict(route=placement, arm_ns=arm["end"]-arm["begin"],
                                cold_ns=calls[0]["end"]-arm["begin"],
                                request_ns=[call["end"]-call["begin"] for call in calls],
                                max_abs=max(call["max_abs"] for call in calls)))
        for a, b in ((0, 3), (1, 2)):
            require([call["output"] for call in arms[a]["calls"]] == [call["output"] for call in arms[b]["calls"]],
                    "workload repeated route output")
        selection_scores = [row["arm_ns"] if objective == "batch" else row["cold_ns"] if objective == "cold"
                            else median(row["request_ns"][1:]) for row in results]
        reports[str(count)] = dict(selected=route, objective=objective, objective_ns=selection_scores, arms=results)
    return dict(backend=key["backend"], calibration_sha256=proof,
                checked_calibration_values=reviewed["words"], checked_workload_values=total, workloads=reports)


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
