#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute compact K32 performance and physical admission checks from public records."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parents[1] / "docs/research/reduce11.json"
CASES = {
    "tree-smoke": ("tree", 2, 3, ("real-q4",)),
    "shared-smoke": ("shared", 2, 3, ("shared-short",)),
    "tree-study": ("tree", 8, 6, ("real-q4", "short", "rows")),
    "shared-study": ("shared", 8, 6, ("shared-wide", "shared-mixed", "shared-i8")),
}
IMAGES = {
    "compact": ("6198f352385922764f54504f459a25755d110142642f0078732e75676d7e672d", 2584),
    "shared": ("de560527ef574966c8580e89856abb9b053a7ce5338da027e2e9a900d5df9b61", 2244),
}
MODES = {16: (8, 8, 32), 18: (8, 4, 64), 19: (4, 4, 64)}
ORDERS = {"ordered": 1, "tree": 2, "shared": 3}
ZERO = ("h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes", "code_d2h_bytes",
        "allocations", "releases", "bindings", "alloc_ns", "upload_ns", "download_ns", "bind_ns")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, low, high=None):
    return type(value) is int and value >= low and (high is None or value <= high)


def digest(value):
    return isinstance(value, str) and len(value) == 64 and all(ch in "0123456789abcdef" for ch in value)


def spans(shape):
    m, n, g, mode, order = shape
    abits, wbits, limit = MODES[mode]
    require(integer(m, 1, 32) and integer(n, 128, 4096) and n % 128 == 0 and integer(g, 1, limit)
            and g * m <= 64 and (order == 1 or (g >= 2 and (order == 3 or mode == 19))), "physical contract")
    pitch = ((m + 3) // 4) * 4
    return [(32 + (g-1)*pitch)*4*abits, n*g*4*wbits, 2*n*(1 if order == 3 else g), m*n*4]


def validate_case(case, reduction, repeats, samples):
    mode = case["logical"]["mode"]
    m, n, k = (case["logical"][dim] for dim in "mnk")
    require(mode in MODES and all(integer(value, 1) for value in (m,n,k)) and k % 32 == 0, "logical contract")
    plans = case["plans"]
    require(set(plans) <= {"0", "1"} and plans and all(plans.values()) and
            case["strategy"] == ("stripe" if len(plans) == 2 else "single"), "active owner or strategy")
    image = IMAGES["shared" if reduction == "shared" else "compact"]
    require((case["image"]["sha256"], case["image"]["bytes"]) == image and case["repeats"] == repeats,
            "image or repeat count")
    physical = 0
    for pd, shapes in plans.items():
        actual = [spans(shape) for shape in shapes]
        require(actual == case["spans"][pd] and all(shape[2:] == [k//32,mode,ORDERS[reduction]] for shape in shapes),
                "buffer extents or order")
        physical += sum(shape[0]*shape[1] for shape in shapes)
        bounds = case["bounds"][pd]
        require((not bounds if reduction == "ordered" else len(bounds) == len(shapes) and
                 all(integer(b,0,1<<24) for b in bounds)), "exactness bound")
        capacity = case["placement"][pd]
        require(integer(capacity["budget"],0) and integer(capacity["active"],0,capacity["budget"])
                and integer(capacity["ordinary"],0), "workspace extent")
    require(physical == ((n + 127)//128)*128*m, "physical coverage")
    require(len(case["queue_deltas"]) == 2, "queue telemetry")
    for pd, queues in enumerate(case["queue_deltas"]):
        require(queues and all(integer(v,0) for v in queues) and
                sum(queues) == len(plans.get(str(pd),())) * repeats * samples * 2, "hardware launch count")
    require(len(case["rows"]) == 2 and integer(case["setup_ns"],1), "activation count or setup timing")
    launches = sum(map(len,plans.values())) * repeats * samples
    for row in case["rows"]:
        count, times, outputs = (row[key] for key in ("counters", "samples_ns", "outputs"))
        require(len(times) == samples and all(integer(v,1) for v in times), "wall samples")
        require(all(count[k] == 0 for k in ZERO) and count["launch_attempts"] == count["launches"] == launches and
                count["waits"] == samples * len(plans) and all(integer(count[k],1) for k in ("launch_ns", "wait_ns")),
                "timed traffic, launches or terminal waits")
        require(len(outputs) == 1 and digest(outputs[0]), "output fingerprint")
    outputs = [row["outputs"] for row in case["rows"]]
    require(outputs[0] != outputs[1], "activation control")
    return outputs


def replay(doc):
    require(doc["schema"] == 1 and doc["scope"] == "resident-compact-k32", "dataset scope")
    require([w["kind"] for w in doc["windows"]] == list(CASES), "experiment inventory")
    results, fixtures = [], {}
    for window in doc["windows"]:
        require(digest(window["proof_source_sha256"]), "compiler fingerprint")
        candidate, repeats, samples, names = CASES[window["kind"]]
        require(len(window["cases"]) == 4*len(names), "comparison count")
        for i,name in enumerate(names):
            compare = window["cases"][4*i:4*i+4]
            routes = ("ordered",candidate,candidate,"ordered")
            require([c["policy"] for c in compare] == list(routes), "ABBA treatment order")
            geometry = {pd:[s[:-1] for s in shapes] for pd,shapes in compare[0]["plans"].items()}
            values = {r:dict(initial=[], first=[], warm=[], setup=[]) for r in routes}
            for case, route in zip(compare,routes,strict=True):
                outputs = validate_case(case, route, repeats, samples)
                require({pd:[s[:-1] for s in shapes] for pd,shapes in case["plans"].items()} == geometry and
                        case["workload"] == name and case["logical"] == compare[0]["logical"], "matched geometry")
                require(fixtures.setdefault(name, outputs) == outputs, "full readback differs between arms")
                v = values[route]
                v["setup"].append(case["setup_ns"])
                v["initial"].append(case["rows"][0]["samples_ns"][0])
                for row in case["rows"]:
                    v["first"].append(row["samples_ns"][0])
                    v["warm"].extend(row["samples_ns"][1:])
            summary = {r:{phase:median(data)/((1e6 if phase == "setup" else repeats*1000))
                          for phase,data in group.items()} for r,group in values.items()}
            results.append(dict(kind=window["kind"],name=name,logical=compare[0]["logical"],geometry=geometry,
                                ordered=summary["ordered"],candidate=summary[candidate],
                                speedup=summary["ordered"]["warm"]/summary[candidate]["warm"]))
    return results


def self_test(doc):
    replay(doc)
    for field, replacement in (("queue_deltas", [[0],[0]]), ("repeats", 1), ("bounds", {"0":[(1<<24)+1]}),
                               ("image", {"sha256":"0"*64,"bytes":2584})):
        wrong = deepcopy(doc)
        wrong["windows"][0]["cases"][1][field] = replacement
        try:
            replay(wrong)
        except ValueError:
            continue
        raise AssertionError(f"accepted changed {field}")
    for field in ("copy_bytes", "waits"):
        wrong = deepcopy(doc)
        wrong["windows"][0]["cases"][1]["rows"][1]["counters"][field] += 1
        try:
            replay(wrong)
        except ValueError:
            continue
        raise AssertionError(f"accepted changed {field}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--table", action="store_true")
    options = parser.parse_args()
    raw = DATA.read_bytes()
    doc = json.loads(raw)
    rows = replay(doc)
    if options.self_test:
        self_test(doc)
        print(f"PASS reduction replay ({len(rows)} comparisons; SHA-256 {sha256(raw).hexdigest()})")
    if options.table or not options.self_test:
        print("| Window | Workload | M x N x K | Initial us | Block-first us | Warm us | Setup ms | Speedup |")
        print("|---|---|---:|---:|---:|---:|---:|---:|")
        for row in rows:
            a,b = row["ordered"],row["candidate"]
            shape = " x ".join(str(row["logical"][d]) for d in "mnk")
            print(f"| {row['kind']} | {row['name']} | {shape} | {a['initial']:.3f} / {b['initial']:.3f} | "
                  f"{a['first']:.3f} / {b['first']:.3f} | "
                  f"{a['warm']:.3f} / {b['warm']:.3f} | {a['setup']:.3f} / {b['setup']:.3f} | {row['speedup']:.3f}x |")


if __name__ == "__main__":
    main()
