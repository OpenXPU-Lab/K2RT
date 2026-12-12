#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay dataflow timing, geometry, transport and completion observations."""

from argparse import ArgumentParser
from copy import deepcopy
from functools import reduce
from hashlib import sha256
import json
from math import isfinite
from operator import or_
from pathlib import Path
import re
from statistics import median
from struct import pack


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/research/flow11.json"
MODE = {16: (8, 8), 18: (8, 4), 19: (4, 4)}
DOT, FIXED, DYNAMIC, RESTORE = "k2rt_block8", "k2rt_bridge11", "k2rt_bridge11_dynamic", "k2rt_rowscale11"
SHARED, FAST = "k2rt_shared11", "k2rt_bridge11_fast"
DYNAMIC_FAST, DYNAMIC_MAX = "k2rt_bridge11_dynamic_fast", "k2rt_bridge11_dynamic_max"
FAMILIES = {DOT: "compact", SHARED: "shared", FIXED: "fixed", FAST: "fast", DYNAMIC: "dynamic",
            DYNAMIC_FAST: "dynamic_fast", DYNAMIC_MAX: "dynamic_max", RESTORE: "rowscale"}
FIXED_BRIDGES = ("fixed", "fast")
DYNAMIC_BRIDGES = ("dynamic", "dynamic_fast", "dynamic_max")
DEVELOPMENT_DYNAMIC_MAX = "f61c174b5f25d1a03cab84f03e03b202b6109dab000d39b865026aebda42b23f"
FIXED_DYNAMIC_MAX = "db7e76e7d9eed720f4d9fd04faf35cb9acb141564a3522ebe22822112cfae967"
COUNT = ("h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes", "code_d2h_bytes", "allocations", "releases",
         "bindings", "launch_attempts", "launches", "waits", "alloc_ns", "upload_ns", "download_ns", "bind_ns",
         "launch_ns", "wait_ns")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return sha256(data).hexdigest()


def int_list(values, size, least=0):
    return len(values) == size and all(type(v) is int and v >= least for v in values)


def sha(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def qualification(case):
    if case["kind"] == "chain":
        pin = case["images"].get("dynamic_max")
    else:
        pin = case["image_sha256"] if case["bridge"] == "dynamic_max" else None
    require(pin in (None, DEVELOPMENT_DYNAMIC_MAX, FIXED_DYNAMIC_MAX), "unknown dynamic_max image identity")
    return "development" if pin == DEVELOPMENT_DYNAMIC_MAX else "tested"


def plane(n, unit):
    return (n + unit - 1) // unit * unit


def x_bytes(m, groups, mode):
    return (32 + (groups - 1) * plane(m, 4)) * 4 * MODE[mode][0]


def layer_geometry(workload):
    k, rows, layers = (workload[key] for key in ("k", "m", "layers"))
    require(type(rows) is int and 1 <= rows <= 64 and layers, "logical batch or layers")
    geometry = []
    for index, layer in enumerate(layers):
        n, mode = layer["n"], layer["mode"]
        require(type(k) is int and 32 <= k <= (1024 if mode == 16 else 2048) and k % 32 == 0 and
                mode in MODE and type(n) is int and 1 <= n <= 4096, "logical projection shape")
        if index + 1 != len(layers):
            shift, relu = layer["shift"], layer["relu"]
            require(type(relu) is bool and (shift is None or type(shift) is int and 0 <= shift <= 30) and
                    32 <= n <= 1024 and n % 32 == 0, "logical activation edge")
        else:
            require(layer.get("shift", 0) == 0 and layer.get("relu", False) is False, "terminal output must remain FP32")
        geometry.append((n, plane(n, 128), k // 32, mode))
        k = n
    return geometry


def counted(observed, checks):
    require(set(observed) == set(COUNT) and int_list(list(observed.values()), len(COUNT)), "counter schema")
    core = {name: 0 for name in COUNT if not name.endswith("_ns")}
    core.update(checks)
    require(all(observed[key] == value for key, value in core.items()), "counter mismatch")


def queue(case, expected):
    actual = case["queue_delta"]
    require(len(actual) == 2 and all(int_list(deltas, 8) for deltas in actual) and
            list(map(sum, actual)) == expected, "physical queue issue mismatch")


def validate_layout(workload, case):
    geometry = layer_geometry(workload)
    layers, execution, plans = workload["layers"], case["execution"], case["plans"]
    require(execution in ("host", "resident", "fenced") and case["strategy"] in ("single", "auto", "stripe") and
            case["memory"] in ("auto", "hbm", "shadow") and case["pd"] in ("0", "1", "both") and plans and
            set(plans) <= ({"0", "1"} if case["pd"] == "both" else {case["pd"]}) and
            (case["strategy"] != "single" or len(plans) == 1), "requested and observed physical route")
    require(set(case["storage"]) == set(plans), "storage/plan PD mismatch")
    h2d = d2h = records = rows = 0
    used, orders = set(), {}
    for pd, commands in plans.items():
        require(commands and commands[0][0] in (DOT, SHARED), "missing first projection")
        size = 0
        regions = 2 * len(geometry)
        pending, index = False, 0
        while index < len(commands):
            first_tile = index == 0
            m = commands[index][1]
            require(type(m) is int and 1 <= m <= 32, "physical row tile")
            rows += m
            for i, (logical_n, n, groups, mode) in enumerate(geometry):
                symbol, *args, order = commands[index]
                require(m * groups <= 64 and args == [m, n, groups, mode] and order in (1, 2, 3) and
                        symbol == (SHARED if order == 3 else DOT) and (order == 1 or execution != "host" and groups >= 2) and
                        (order != 2 or mode == 19) and orders.setdefault(i, order) == order, "physical projection shape or order")
                used.add(FAMILIES[symbol])
                if first_tile:
                    size += n * (groups * 4 * MODE[mode][1] + 2 * (1 if order == 3 else groups)) + 256
                index += 1
                xb, yb = x_bytes(m, groups, mode), m * n * 4
                if i == 0 or execution == "host":
                    h2d += xb
                if i == 0:
                    size += xb + 128
                    regions += 1
                if i + 1 == len(geometry) or execution == "host":
                    d2h += yb
                size += 32 * n * 4 + 128
                regions += 1
                if pending:
                    require(commands[index] == [RESTORE, m, n], "dynamic projection is missing its row factors")
                    index += 1
                    size += yb + 128
                    regions += 1
                    used.add("rowscale")
                    pending = False
                if i + 1 == len(geometry):
                    continue
                next_groups, next_mode = geometry[i + 1][2:]
                shift, relu = layers[i]["shift"], layers[i]["relu"]
                size += x_bytes(m, next_groups, next_mode) + 128
                regions += 1
                if execution == "host":
                    require(shift is not None, "dynamic edge in fixed host control")
                    continue
                flags = 2 | (MODE[next_mode][0] == 4) | (int(relu) << 2)
                if shift is None:
                    symbol = commands[index][0]
                    require(symbol == DYNAMIC or symbol in (DYNAMIC_FAST, DYNAMIC_MAX) and next_groups >= 2,
                            "unknown dynamic bridge variant")
                    want, record = [symbol, m, logical_n, n, flags], m * 64
                    pending = True
                    used.add(FAMILIES[symbol])
                else:
                    symbol = commands[index][0]
                    require(symbol == FIXED or (symbol == FAST and m >= 6), "invalid fixed bridge variant or geometry")
                    want, record = [symbol, m, logical_n, n, shift, flags], next_groups * 64
                    used.add(FAMILIES[symbol])
                require(commands[index] == want, "physical activation edge")
                index += 1
                records += record
                size += record + 128
                regions += 1
        placement = case["storage"][pd]
        active, ordinary, budget, allocations = (placement[k] for k in ("active", "ordinary", "budget", "allocations"))
        require(int_list([active, ordinary, budget, allocations], 4) and active + ordinary == size and 0 < allocations <= regions and
                active <= budget and (case["memory"] == "auto" or active == 0) and
                (case["memory"] != "hbm" or allocations == regions), "guarded allocation budget or placement")
    require(rows == workload["m"] and set(case["images"]) == used and all(map(sha, case["images"].values())) and
            all(case["offered_images"].get(k) == case["images"][k] for k in used) and
            all(k in FAMILIES.values() and sha(v) for k, v in case["offered_images"].items()) and
            type(case["tree_requested"]) is bool and (2 not in orders.values() or case["tree_requested"] is True),
            "missing physical coverage or image identity")
    return h2d, d2h, records


def chain(workload, case):
    h2d, d2h, records = validate_layout(workload, case)
    rows, width = workload["m"], workload["layers"][-1]["n"]
    inputs, refs = workload["input_sha256"], workload["reference_sha256"]
    length, valid, reps = len(inputs), workload["valid_rows"], case["repetitions"]
    require(length == len(refs) and length != 0 and (length == 1 or len(set(inputs)) > 1 and len(set(refs)) > 1) and
            all(map(sha, (*inputs, *refs, *workload["weight_sha256"], workload["output_sha256"]))) and
            len(workload["weight_sha256"]) == len(workload["layers"]) and
            type(valid) is int and (length - 1) * rows < valid <= length * rows and type(reps) is int and 1 <= reps <= 100,
            "input/reference or row denominator")
    require(case["output_sha256"] == workload["output_sha256"] and
            case["output_B"] == length * rows * width * 4 and case["retired"] is True and case["storage_verified"] is True,
            "logical output or successful retirement")
    require(case["encoder"] in (("c", "python") if case["execution"] == "host" else ("device",)) and
            (sha(case["control_sha256"]) if case["encoder"] == "c" else case["control_sha256"] is None), "host control identity")
    requests = length * reps
    launches = sum(map(len, case["plans"].values()))
    waits = len(case["plans"]) if case["execution"] == "resident" else launches
    counts = case["counters"]
    counted(counts, dict(h2d_bytes=h2d * requests, d2h_bytes=(d2h + records) * requests,
                         launch_attempts=launches * requests, launches=launches * requests, waits=waits * requests))
    queue(case, [len(case["plans"].get(str(pd), [])) * requests for pd in range(2)])
    require(case["calls"] == requests * (launches if case["execution"] == "host" else 1), "Python-to-native graph calls")
    timing = case["pack_request_ns"]
    require(type(case["setup_ns"]) is int and case["setup_ns"] > 0 and len(timing) == requests and
            all(int_list(t, 2, 1) for t in timing), "setup or per-request clocks")
    summary = {}
    for name, intervals in (("pack", [t[0] for t in timing]), ("request", [t[1] for t in timing]),
                            ("pack_plus_request", [sum(t) for t in timing])):
        summary[name] = dict(median_ns=median(intervals), median_after_first_ns=median(intervals[1:]) if requests > 1 else None,
                             total_ns=sum(intervals), first_ns=intervals[0])
    return dict(requests=requests, rows_executed=rows * requests, rows_useful=valid * reps,
                requests_after_first=requests - 1, useful_rows_after_first=valid * reps - min(rows, valid),
                useful_input_B=valid * workload["k"] * reps, useful_output_B=valid * width * 4 * reps,
                output_B=case["output_B"], status_B=records * requests, physical_launches=counts["launches"],
                waits=counts["waits"], calls=case["calls"], h2d_B=counts["h2d_bytes"], d2h_B=counts["d2h_bytes"],
                setup_ns=case["setup_ns"], timing=summary)


def positive_power_of_two(word):
    fraction = word & 0x7FFFFF
    return 0 < word < 0x7F800000 and (fraction == 0 if word >> 23 else fraction & (fraction - 1) == 0)


def bridge(case):
    md, kind, pd = case["metadata_u32"], case["bridge"], case["pd"]
    shape = case["shape"]
    require(type(pd) is int and pd in (0, 1) and kind in (*FIXED_BRIDGES, *DYNAMIC_BRIDGES, "rowscale") and type(case["noop"]) is bool and
            all(case[field] is True for field in ("guards", "input_unchanged", "retired")) and sha(case["image_sha256"]),
            "isolated bridge identity or guards")
    m, k = shape[:2]
    require(int_list(shape, 2 if kind == "rowscale" else 4 if kind in DYNAMIC_BRIDGES else 5) and 1 <= m <= 32, "bridge shape")
    status = case["outputs"]["packed"]
    expected = case["fixture"]
    require(sha(status) and status == expected["packed_sha256"] and sha(expected["input_sha256"]), "packed bridge output")
    rejected = 0
    if case["noop"]:
        attempted = [1, 63, 128, 0] if kind in DYNAMIC_BRIDGES else [1, 63, 128, 4, 0]
        require(kind != "rowscale" and shape == attempted and md == [] and
                status == digest(bytes([0xA5]) * 4096), "negative bridge control must retain sentinels")
        meta = bytes([0x5A]) * (64 if kind in DYNAMIC_BRIDGES else 256)
        spans = (512, 4096, len(meta))
    else:
        if kind == "rowscale":
            require(128 <= k <= 4096 and k % 128 == 0, "row scaling geometry")
            spans = (m * k * 4, m * k * 4, m * 64)
        else:
            flags = shape[-1]
            require(32 <= k <= 1024 and k % 32 == 0 and m * (k // 32) <= 64 and
                    k <= shape[2] <= 1 << 25 and shape[2] % 128 == 0 and flags <= 7 and
                    (kind in DYNAMIC_BRIDGES or shape[3] <= 30), "bridge encode geometry")
            groups = k // 32
            pitch = plane(m, 4) if flags & 2 else 32
            spans = (((m - 1) * shape[2] + k) * 4,
                     ((groups - 1) * pitch + 32) * (16 if flags & 1 else 32), (m if kind in DYNAMIC_BRIDGES else groups) * 64)
        require(len(md) * 64 == spans[2] and all(int_list(row, 2) and max(row) < 1 << 32 for row in md), "bridge status extent")
        if kind in FIXED_BRIDGES:
            require(all(a < 1 << m and b == 0 for a, b in md), "fixed nonfinite mask")
            rejected = reduce(or_, (a for a, _ in md), 0).bit_count()
        elif kind in DYNAMIC_BRIDGES:
            require(all((f == 0 and e == 1) or (positive_power_of_two(f) and e == 0) for f, e in md), "dynamic scale/status word")
            rejected = sum(e for _, e in md)
        else:
            rejected = sum(e != 0 or not 0 < f < 0x7F800000 for f, e in md)
        meta = b"".join(pack("<16I", *row, *([0] * 14)) for row in md)
    require(expected["payload_B"] == list(spans) and digest(meta) == expected["meta_sha256"] and
            case["outputs"] == ({"packed": status} if kind == "rowscale" else {"packed": status, "meta": digest(meta)}),
            "metadata, reference or bridge output extent")
    counted(case["counters"], dict(launch_attempts=1, launches=1, waits=1))
    queue(case, [int(pd == p) for p in (0, 1)])
    return dict(launches=1, fixture_rows=m, rejected_rows=rejected, useful_rows=0 if case["noop"] else m - rejected,
                status_B=0 if kind == "rowscale" else spans[2],
                noop=case["noop"], kernel_interval_h2d_B=0, kernel_interval_d2h_B=0)


def replay(data):
    require(data["schema"] == 1 and data["clock"] == "monotonic_ns" and data["windows"], "schema or clock")
    windows = {}
    for window in data["windows"]:
        tag, state = window["tag"], window["status"]
        require(re.fullmatch(r"flow11[a-z0-9_-]+", tag) and tag not in windows and window["cases"] and
                state in ("passed", "failed", "no-receipt"), "window inventory")
        results = {}
        for case in window["cases"]:
            cid, stage = case["id"], case["status"]
            require(re.fullmatch(r"[a-z0-9_-]+", cid) and cid not in results and
                    stage in ("passed", "failed", "not-run", "unknown") and (state != "passed" or stage == "passed") and
                    (state != "no-receipt" or stage == "unknown"), "case status")
            if stage != "passed":
                failed = {"rc": case.get("rc")} if stage == "failed" else {}
                if "queue_delta" in case:
                    require(stage == "failed" and len(case["queue_delta"]) == 2 and
                            all(int_list(row, 8) for row in case["queue_delta"]), "partial queue observation")
                    failed["physical_issues_observed"] = list(map(sum, case["queue_delta"]))
                results[cid] = {"status": stage, **failed}
                continue
            require(type(case["rc"]) is int and case["rc"] == 0 and isfinite(case["wall_process_s"]) and case["wall_process_s"] > 0 and
                    all(sha(window["build"][key]) for key in ("native", "owner", "xre")) and
                    type(window["platform_group"]) is int and window["platform_group"] > 0, "worker completion or binary identity")
            if case["kind"] == "chain":
                require(all(sha(window["source_sha256"][key]) for key in ("chain_compiler", "chain_runtime", "chain_runner")),
                        "chain implementation identity")
                observed = chain(data["workloads"][case["workload"]], case)
            else:
                require(case["kind"] == "bridge", "unknown experiment kind")
                require(all(sha(window["source_sha256"][key]) for key in ("bridge_runner", "bridge_contract")),
                        "bridge implementation identity")
                observed = bridge(case)
            evidence = qualification(case)
            require(case["qualification"] == evidence, "image qualification changed")
            results[cid] = {"status": stage, "qualification": evidence, **observed}
        windows[tag] = {"status": state, "platform_group": window.get("platform_group"), "build": window["build"],
                        "source_sha256": window.get("source_sha256", {}), "cases": results}
    return windows


def check_fixtures(data, directory):
    import sys

    sys.path.insert(0, str(ROOT))
    from examples.dataflow.fixtures import verify_bundle

    for name, workload in data["workloads"].items():
        require(re.fullmatch(r"[a-z0-9_-]+", name), "fixture path")
        path = directory / name
        proof = verify_bundle(path)
        spec = json.loads((path / "spec.json").read_bytes())
        require(workload["valid_rows"] == proof["valid"] and
                [workload[key] for key in ("k", "m")] == [spec[key] for key in ("k", "m")] and
                workload["input_sha256"] == [spec["sha256"][key] for key in spec["inputs"]] and
                workload["reference_sha256"] == [spec["sha256"][key] for key in spec["refs"]] and
                workload["weight_sha256"] == [spec["sha256"][layer["w"]] for layer in spec["layers"]] and
                workload["output_sha256"] == digest(b"".join((path / key).read_bytes() for key in spec["refs"])),
                "regenerated reference or bundle identity")


def self_test(data):
    replay(data)
    selected = {}
    for wi, window in enumerate(data["windows"]):
        for ci, case in enumerate(window["cases"]):
            if case["status"] == "passed":
                selected.setdefault(case["kind"], (wi, ci))
    for kind, (wi, ci) in selected.items():
        shared = (("rc", 1), ("queue_delta", [[0] * 8 for _ in range(2)]), ("retired", False), ("qualification", "unknown"))
        specific = (("calls", 0), ("output_sha256", "0" * 64), ("pack_request_ns", []), ("storage", {})) if kind == "chain" else (
            ("outputs", {"packed": "0" * 64}), ("shape", [1, 63, 128, 4, 0]), ("guards", False))
        for key, val in (*shared, *specific):
            bad = deepcopy(data)
            bad["windows"][wi]["cases"][ci][key] = val
            try:
                replay(bad)
            except (ValueError, KeyError, IndexError):
                continue
            raise ValueError(f"mutated {kind} {key} passed")
        bad = deepcopy(data)
        bad["windows"][wi]["cases"][ci]["counters"]["d2h_bytes"] += 64
        try:
            replay(bad)
        except ValueError:
            continue
        raise ValueError(f"mutated {kind} download counter passed")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--fixtures", type=Path, help="optionally rerun every known logical fixture from generated inputs")
    args = parser.parse_args()
    try:
        data = json.loads(args.data.read_bytes())
        result = replay(data)
        if args.self_test:
            self_test(data)
        if args.fixtures:
            check_fixtures(data, args.fixtures)
        print(json.dumps(result, indent=2))
    except (ValueError, OSError, KeyError, IndexError, TypeError) as exc:
        parser.exit(1, f"Flow11 evidence rejected: {exc}\n")


if __name__ == "__main__":
    main()
