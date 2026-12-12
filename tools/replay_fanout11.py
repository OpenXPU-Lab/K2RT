#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay same-input fanout launch, traffic, retention and latency evidence."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
from statistics import median
import sys

if __package__:
    from .replay_flow11 import (COUNT, DOT, DYNAMIC, DYNAMIC_FAST, FAMILIES, FAST, FIXED, MODE, RESTORE, SHARED,
                                counted, digest, int_list, layer_geometry, plane, queue, require, sha, x_bytes)
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from replay_flow11 import (COUNT, DOT, DYNAMIC, DYNAMIC_FAST, FAMILIES, FAST, FIXED, MODE, RESTORE, SHARED,
                               counted, digest, int_list, layer_geometry, plane, queue, require, sha, x_bytes)


DATA = Path(__file__).resolve().parents[1] / "docs/research/fanout11.json"
DATA_SHA256 = "7a4ec2c3db78212d289563ce28bc848b26dc338146779b0370a0bee8b4d7f8b5"
NAMES = ("mix-small", "dynamic-three", "dynamic-wide")
ORDER = ("duplicate", "reuse", "reuse", "duplicate")
IMAGES = {
    "shared": "de560527ef574966c8580e89856abb9b053a7ce5338da027e2e9a900d5df9b61",
    "fast": "2aa66fce9d8b4e1b654ace2cb8d4a3cc8c4fb77d5846c0e4f990cd0fa7ec629d",
    "fixed": "ff785543b8986606be67c6cdf0e859e90e49a3b23bb1eb39c2f3c331c43add18",
    "dynamic_fast": "2dcb0f8247f01cbf65a9f569190cc6cb5fc339050c63e7cab664c838d88a240d",
    "rowscale": "d14106ab5b64de275145d9d925342b4d345e6928473a19bcb4fa7e3d82933665",
}


def check_bridge(command, m, layer, physical_n, consumer):
    g, mode = consumer[2:]
    shift, relu = layer["shift"], layer["relu"]
    symbol = command[0]
    flags = 2 | int(MODE[mode][0] == 4) | (int(relu) << 2)
    prefix = [symbol, m, layer["n"], physical_n]
    if shift is None:
        require(symbol in (DYNAMIC, DYNAMIC_FAST) and (symbol != DYNAMIC_FAST or g >= 2)
                and command == prefix + [flags], "dynamic branch encoding")
        return m*64
    require((symbol == FIXED or symbol == FAST and m >= 6) and command == prefix + [shift, flags],
            "fixed branch encoding")
    return g*64


def layout(workload, case):
    base = layer_geometry(workload)
    layers = workload["layers"]
    root_n, _, groups, mode = base[-1]
    peer_n = workload["peer_n"]
    require(peer_n == (root_n+1)//2 and len(layers) >= 2, "logical terminal dimensions")
    geometry = base + [(peer_n, plane(peer_n,128), groups, mode)]
    terminal = len(base)-1
    plans = case["plans"]
    require(plans and set(plans) <= {"0", "1"} and set(case["storage"]) == set(plans), "owner-local plan")
    all_rows = packed = terminal_bytes = meta = bridges = restores = 0
    used, common = set(), {}
    for pd, commands in plans.items():
        require(commands and all(cmd[0] in FAMILIES for cmd in commands), "unknown command")
        used.update(FAMILIES[cmd[0]] for cmd in commands)
        # One row tile per owner in the published window. Constant guards are 2 per buffer.
        m = commands[0][1]
        require(type(m) is int and 1 <= m <= 32, "physical rows")
        all_rows += m
        packed += x_bytes(m, geometry[0][2], geometry[0][3])
        size = x_bytes(m, geometry[0][2], geometry[0][3]) + 128
        regions, index, prior_bridge = 1, 0, None
        for i, (_, n, g, mode) in enumerate(geometry):
            if i == terminal+1 and case["policy"] == "duplicate":
                require(index < len(commands) and commands[index] == prior_bridge,
                        "duplicate control changed terminal activation ABI")
                record = check_bridge(commands[index],m,layers[terminal-1],geometry[terminal-1][1],geometry[i])
                size += x_bytes(m,g,mode) + record + 256
                regions += 2
                meta += record
                bridges += 1
                index += 1
            require(index < len(commands), "missing projection")
            symbol, *args, order = commands[index]
            require(i not in common or common[i] == order, "projection order differs by owner")
            common[i] = order
            require(args == [m,n,g,mode] and m*g <= 64 and order in (1,2,3) and
                    symbol == (SHARED if order == 3 else DOT) and (order == 1 or g >= 2) and
                    (order != 2 or mode == 19), "physical projection geometry or order")
            index += 1
            size += n*g*4*MODE[mode][1] + 2*n*(1 if order == 3 else g) + 256
            size += 32*n*4 + 128
            regions += 3
            y = m*n*4
            previous = min(i, terminal)-1
            if previous >= 0 and layers[previous]["shift"] is None:
                require(index < len(commands) and commands[index] == [RESTORE,m,n], "missing branch FP32 restoration")
                index += 1
                size += y + 128
                regions += 1
                restores += 1
            if i >= terminal:
                terminal_bytes += y
                continue
            require(index < len(commands), "missing activation encoding")
            prior_bridge = commands[index]
            consumer = geometry[i+1]
            record = check_bridge(prior_bridge,m,layers[i],n,consumer)
            size += x_bytes(m,consumer[2],consumer[3]) + record + 256
            regions += 2
            meta += record
            bridges += 1
            index += 1
        require(index == len(commands), "extra device commands")
        storage = case["storage"][pd]
        active, ordinary, budget, allocations = (storage[k] for k in ("active","ordinary","budget","allocations"))
        require(int_list([active,ordinary,budget,allocations],4) and active+ordinary == size and active <= budget
                and 0 < allocations <= regions, "guarded placement extent")
    require(all_rows == workload["m"] and set(case["images"]) == used and
            all(IMAGES.get(family) == case["images"][family] for family in used), "physical coverage or image identity")
    return dict(h2d=packed, d2h=terminal_bytes+meta, status=meta, bridges=bridges,
                restores=restores, launches=sum(map(len,plans.values())), waits=len(plans))


def check_case(workload, case, samples, inputs):
    traffic = layout(workload,case)
    requests = samples*inputs
    require(case["calls"] == requests and case["retired"] is True and case["storage_verified"] is True and
            type(case["original_readback_rehashed"]) is bool,
            "request calls or retirement evidence")
    require(case["output_sha256"] == workload["output_sha256"] and
            case["output_bytes"] == inputs*workload["m"]*(workload["layers"][-1]["n"]+workload["peer_n"])*4,
            "whole output fingerprint or length")
    counted(case["counters"], dict(h2d_bytes=traffic["h2d"]*requests, d2h_bytes=traffic["d2h"]*requests,
                                  launches=traffic["launches"]*requests, launch_attempts=traffic["launches"]*requests,
                                  waits=traffic["waits"]*requests))
    require(set(case["counters"]) == set(COUNT), "counter schema")
    queue(case,[len(case["plans"].get(str(i),()))*requests for i in range(2)])
    values = case["pack_request_ns"]
    require(len(values) == requests and all(int_list(pair,2,1) for pair in values) and
            type(case["setup_ns"]) is int and case["setup_ns"] > 0, "per-request pack or execution clock")
    return traffic


def replay(doc):
    require((doc["schema"],doc["scope"],doc["samples_per_input"],doc["input_count"]) ==
            (1,"device-fanout-fresh-request",12,2), "dataset scope")
    require(list(doc["workloads"]) == list(NAMES) and len(doc["cases"]) == 12 and
            set(doc["source_sha256"]) == {"compiler","runtime","runner"} and
            all(sha(x) for x in doc["source_sha256"].values()), "publication inventory")
    results = {}
    for i,name in enumerate(NAMES):
        workload = doc["workloads"][name]
        inputs, outputs = workload["input_sha256"],workload["reference_sha256"]
        require(len(set(inputs)) == len(set(outputs)) == 2 and
                all(map(sha,(*inputs,*outputs,workload["output_sha256"]))), "input and output identities")
        cases = doc["cases"][4*i:4*i+4]
        require(all(c["workload"] == name for c in cases) and tuple(c["policy"] for c in cases) == ORDER,
                "ABBA comparison order")
        stats, consumers, route = {}, None, None
        for policy in ("duplicate","reuse"):
            arms = [c for c in cases if c["policy"] == policy]
            traffic, second = [check_case(workload,c,12,2) for c in arms]
            require(traffic == second and arms[0]["plans"] == arms[1]["plans"], "comparison arms used different plans")
            plans = arms[0]["plans"]
            current = {pd:[c for c in all_cmd if c[0] in (DOT,SHARED,RESTORE)] for pd,all_cmd in plans.items()}
            if consumers is None:
                consumers, route = current, list(plans)
            require(consumers == current and route == list(plans), "reuse changed projections, restores or owners")
            first = [c["pack_request_ns"][0][1] for c in arms]
            warm = [item for c in arms for item in c["pack_request_ns"][2:]]
            stats[policy] = dict(traffic, initial_ns=median(first), request_ns=median(b for _,b in warm),
                                 pack_request_ns=median(a+b for a,b in warm), setup_ns=median(c["setup_ns"] for c in arms))
        duplicate, reuse = stats["duplicate"],stats["reuse"]
        require(all(duplicate[key] == reuse[key] for key in ("h2d","waits","restores")) and
                duplicate["launches"]-reuse["launches"] == duplicate["bridges"]-reuse["bridges"] == reuse["waits"] and
                duplicate["d2h"]-reuse["d2h"] == duplicate["status"]-reuse["status"] > 0,
                "sharing failed to remove exactly one encoding per row tile")
        results[name] = stats
    return results


def self_test(doc):
    replay(doc)
    for field, changed in (("policy","duplicate"),("output_sha256","0"*64),("queue_delta",[[0]*8,[0]*8])):
        bad = deepcopy(doc)
        bad["cases"][1][field] = changed
        try:
            replay(bad)
        except ValueError:
            continue
        raise AssertionError("accepted altered " + field)
    for mutate in (
        lambda c: c["counters"].__setitem__("waits", c["counters"]["waits"]+1),
        lambda c: c["plans"]["0"].pop(),
        lambda c: c["pack_request_ns"][2].__setitem__(0,0),
        lambda c: c["storage"]["0"].__setitem__("active",0),
    ):
        bad = deepcopy(doc)
        mutate(bad["cases"][9])
        try:
            replay(bad)
        except ValueError:
            continue
        raise AssertionError("accepted altered schedule, clock, or counters")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--table",action="store_true")
    args = parser.parse_args()
    raw = DATA.read_bytes()
    require(digest(raw) == DATA_SHA256, "public fanout data fingerprint")
    doc = json.loads(raw)
    results = replay(doc)
    if args.self_test:
        self_test(doc)
        print(f"PASS fanout replay (12 runs, 288 requests; SHA-256 {digest(raw)})")
    if args.table or not args.self_test:
        print("| Workload | Initial request us | Warm request us | Warm pack + request us | Launches/request | Waits/request |")
        print("|---|---:|---:|---:|---:|---:|")
        for name,stats in results.items():
            a,b = stats["duplicate"],stats["reuse"]
            fields = [f"{a[k]/1000:.3f} / {b[k]/1000:.3f}" for k in ("initial_ns","request_ns","pack_request_ns")]
            fields += [f"{a[k]} / {b[k]}" for k in ("launches","waits")]
            print("| " + " | ".join((name,*fields)) + " |")


if __name__ == "__main__":
    main()
