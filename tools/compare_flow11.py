#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute the like-for-like end-to-end table and retain process dispersion."""
from argparse import ArgumentParser
import json
from math import ceil
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_flow11 import DATA, replay, require


def summarize(cases):
    a, b = cases
    for key in ("plans", "storage", "images", "control_sha256", "repetitions", "output_sha256",
                "execution", "bundle_sha256", "encoder", "strategy"):
        require(a[key] == b[key], f"processes differ in {key}")
    for case in cases:
        require(case["qualification"] == "tested" and case["status"] == "passed"
                and case["original_readback_rehashed"] and case["original_metrics_rehashed"],
                "unverified measurement")
    processes = [c["pack_request_ns"][1:] for c in cases]
    total = sorted(p + r for inputs in processes for p, r in inputs)
    req = [r for inputs in processes for _, r in inputs]
    n = sum(len(c["pack_request_ns"]) for c in cases)
    transfer = {key: sum(c["counters"][key] for c in cases) / n for key in
                ("h2d_bytes", "d2h_bytes", "waits", "launches", "upload_ns", "download_ns", "wait_ns", "launch_ns")}
    footprint = {key: sum(v[key] for v in a["storage"].values()) for key in ("active", "ordinary")}
    return dict(process_us=[median(p+r for p, r in inputs)/1000 for inputs in processes],
                first_us=[sum(c["pack_request_ns"][0])/1000 for c in cases],
                setup_ms=[c["setup_ns"]/1e6 for c in cases],
                warm_count=len(req), request_us=median(req)/1000, end_us=median(total)/1000,
                p95_us=total[ceil(.95*len(total))-1]/1000, footprint=footprint, per_request=transfer)


def compare(data):
    replay(data)
    windows = {w["tag"]: w for w in data["windows"]}
    baseline = ("flow11past2", "flow11past3")
    final = ("flow11compilea", "flow11compileb")
    previous = ("flow11fixa", "flow11fixb")
    for tag in (*baseline, *previous, *final):
        w = windows[tag]
        for key in ("chain_compiler", "chain_runtime", "chain_runner", "bridge_contract"):
            require(w["source_sha256"][key] == windows[final[0]]["source_sha256"][key], "runner mismatch")
        require(w["platform_group"] == windows[final[0]]["platform_group"], "mixed platforms")
        if tag in final:
            require(w["source_sha256"]["reduction_selector"] == windows[final[0]]["source_sha256"]["reduction_selector"],
                    "selector mismatch")
        require(w["build"]["xre"] == windows[final[0]]["build"]["xre"], "XRE mismatch")
        require(w["build"] == windows[baseline[0] if tag in baseline else final[0]]["build"], "provider mismatch")
    arms = {tag: {c["workload"]: c for c in windows[tag]["cases"]} for tag in (*baseline, *previous, *final)}
    require(arms[baseline[0]].keys() == arms[baseline[1]].keys() < arms[final[0]].keys()
            == arms[final[1]].keys(), "missing workload")
    table = {}
    for name in arms[final[0]]:
        resident = [arms[t][name] for t in final]
        row = table[name] = {"resident": summarize(resident)}
        earlier = [arms[t][name] for t in previous]
        for key in ("plans", "storage", "images", "output_sha256", "bundle_sha256"):
            require(all(p[key] == resident[0][key] for p in earlier), "changed plan across proof optimization")
        row["earlier_setup_ms"] = [p["setup_ns"]/1e6 for p in earlier]
        if name in arms[baseline[0]]:
            host = [arms[t][name] for t in baseline]
            require(host[0]["encoder"] == "c" and resident[0]["execution"] == "resident", "transfer control")
            require(all(host[0][key] == resident[0][key] for key in
                        ("output_sha256", "bundle_sha256", "repetitions", "memory", "pd", "strategy")),
                    "control contract")
            row["host"] = summarize(host)
    return table


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    rows = compare(json.loads(DATA.read_bytes()))
    if args.table:
        print("| Graph | Host edge us | Device us | Device p95 us | Payload H2D/D2H B | L3/HBM B |")
        print("|---|---:|---:|---:|---:|---:|")
        for key, row in rows.items():
            a = f"{row['host']['end_us']:.2f}" if "host" in row else "n/a"
            b = row["resident"]
            io, mem = b["per_request"], b["footprint"]
            print(f"| {key} | {a} | {b['end_us']:.2f} | {b['p95_us']:.2f} | "
                  f"{io['h2d_bytes']:.0f}/{io['d2h_bytes']:.0f} | {mem['active']}/{mem['ordinary']} |")
    else:
        print(json.dumps(rows, indent=2))
