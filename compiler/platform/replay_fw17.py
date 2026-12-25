# SPDX-License-Identifier: Apache-2.0
"""Recompute the published W17 placement decisions and request statistics."""

from argparse import ArgumentParser
from copy import deepcopy
import json
import math
from pathlib import Path
import re
from statistics import median

if __package__:
    from .routes import choose, require
    from .verify_workloads17 import WORKLOADS, audit_stats
else:
    from routes import choose, require
    from verify_workloads17 import WORKLOADS, audit_stats


SHA = re.compile("[0-9a-f]{64}")


def replay(document):
    key, cal = (document[name] for name in ("key", "calibration"))
    require(document["schema"] == 1 and key["backend"] == "sdk" and document["safe_drain"] is True
            and SHA.fullmatch(document["source"]["transaction"]) and SHA.fullmatch(document["source"]["calibration"]),
            "published W17 provenance")
    require(key["nodes"] == 5 and key["handles"] == 8 and key["shape"] == [32, 896]
            and key["budget"]["pd0"]["granted_bytes"] == [54394880, 0]
            and key["budget"]["rows"]["granted_bytes"] == [53346304, 53346304], "published W17 fixture")
    require(document["device_issued"] == [1300, 650], "published W17 hardware census")
    result = {}
    for count, objective in WORKLOADS.items():
        choice = choose(key, dict(key=key, arms=cal, version=1), objective,
                        archive=document["source"]["calibration"])
        chosen = choice["route"]
        arms = document["workloads"][str(count)]
        other = "rows" if chosen == "pd0" else "pd0"
        require([arm["route"] for arm in arms] == [chosen, other, other, chosen], "published W17 run order")
        metrics = []
        for arm in arms:
            route, calls = arm["route"], arm["calls"]
            require(len(calls) == count and [row["sample"] for row in calls] == [i % 4 for i in range(count)],
                    "published W17 request inventory")
            previous = arm["begin"]
            for row in calls:
                require(previous <= row["begin"] < row["graph_begin"] < row["graph_end"] < row["end"] < arm["end"]
                        and 0 <= row["max_normalized_error"] <= 1 and SHA.fullmatch(row["output"]),
                        "published W17 time or output receipt")
                previous = row["end"]
            audit_stats(arm["loaded"], arm["loaded"], key, route, 0)
            audit_stats(arm["after"], arm["loaded"], key, route, count)
            audit_stats(arm["released"], arm["loaded"], key, route, count, True)
            warm = [row["end"]-row["begin"] for row in calls[1:]]
            metrics.append(dict(route=route, cold_ns=calls[0]["end"]-arm["begin"],
                                batch_ns=arm["end"]-arm["begin"], warm_ns=median(warm) if warm else None))
        for a, b in ((0, 3), (1, 2)):
            require([call["output"] for call in arms[a]["calls"]] == [call["output"] for call in arms[b]["calls"]],
                    "published W17 numerical repeatability")
        result[str(count)] = dict(selected=chosen, objective=objective, arms=metrics)
    return dict(checked_output_values=(16+sum(n*4 for n in WORKLOADS))*math.prod(key["shape"]),
                device_issued=document["device_issued"], workloads=result)


def self_test(document):
    controls = (
        (("safe_drain",), False, "provenance"),
        (("device_issued", 1), 0, "hardware census"),
        (("calibration", 1, "pair"), 1, "pair or run"),
        (("workloads", "1", 0, "released", "pd", 0, "free_bytes"), 0, "workload drain"),
        (("workloads", "4", 0, "calls", 0, "graph_end"), 1, "time or output"),
        (("workloads", "16", 0, "calls", 0, "output"), "0"*64, "numerical repeatability"),
    )
    for path, value, error in controls:
        altered = deepcopy(document)
        cursor = altered
        for part in path[:-1]:
            cursor = cursor[part]
        cursor[path[-1]] = value
        try:
            replay(altered)
        except ValueError as exc:
            require(error in str(exc), "published W17 failed the wrong gate")
        else:
            raise ValueError("published W17 accepted a negative control")
    return len(controls)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path, nargs="?", default=Path(__file__).with_name("fw17-evidence.json"))
    cli.add_argument("--self-test", action="store_true")
    args = cli.parse_args()
    document = json.loads(args.evidence.read_bytes())
    checked = replay(document)
    if args.self_test:
        checked["negative_controls"] = self_test(document)
    print(json.dumps(checked, indent=2))
