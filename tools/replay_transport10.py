#!/usr/bin/env python3
"""Replay the public persistent-worker K200 transport observations."""
from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import re
from statistics import median


DATA = Path(__file__).resolve().parents[1] / "docs/research/transport10.json"
NAMES = ("source-in", "destination-in", "source-out", "destination-out")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def domains(direction):
    require(direction in ("01", "10", "duplex"), "copy direction")
    return (0, 1) if direction == "duplex" else (int(direction[0]),)


def case_metrics(case):
    route, direction, total, packet = (case[k] for k in ("route", "direction", "total_B", "packet_B"))
    ranks = domains(direction)
    require(route in ("host", "edma") and all(type(n) is int and n > 0 for n in (total, packet)) and
            total <= 256 * 1024 and total % packet == 0 and total // packet <= 16 and
            packet % (4096 if route == "edma" else 4) == 0, "unsupported packet shape")
    expected_calls = {(pd, offset) for pd in ranks for offset in range(0, total, packet)}
    samples = []
    for sample in case["rounds"]:
        joined, verified, raw_files, raw_bytes = (sample[k] for k in ("joined_ns", "verified_ns", "raw_files", "raw_B"))
        calls = sample["calls"]
        require(len(calls) == len(expected_calls) and {(pd, offset) for pd, offset, _, _ in calls} == expected_calls and
                all(type(v) is int for v in (joined, verified, raw_files, raw_bytes)) and
                raw_files == 4 * len(ranks) and raw_bytes == raw_files * (total + 8192), "copy or capture coverage")
        previous = {}
        for pd, offset, start, end in sorted(calls):
            require(all(type(v) is int for v in (pd, offset, start, end)) and
                    previous.get(pd, 0) <= start < end <= joined <= verified, "clock ordering")
            previous[pd] = end
        first = min(call[2] for call in calls)
        last = max(call[3] for call in calls)
        samples.append(dict(api_ns=last-first, dispatch_ns=joined, audited_ns=verified,
                            call_count=len(calls), payload_B=total*len(ranks)))
    require(len(samples) >= 2, "cold and warm coverage")
    warm = samples[1:]
    return dict(route=route, direction=direction, total_B=total, packet_B=packet,
                cold=samples[0], warm_rounds=len(warm),
                warm_median_ns={key:median(row[key] for row in warm)
                                for key in ("api_ns", "dispatch_ns", "audited_ns")},
                warm_api_range_ns=[min(row["api_ns"] for row in warm), max(row["api_ns"] for row in warm)])


def replay(document):
    require(document["schema"] == 1 and document["scope"] == "same-card-hbm-persistent-workers-direct-disabled",
            "dataset schema or transport scope")
    results = {}
    for window in document["windows"]:
        name = window["kind"]
        require(name in ("smoke", "study") and name not in results and window["cases"], "window inventory")
        rows = [case_metrics(case) for case in window["cases"]]
        keys = {(r["route"],r["direction"],r["total_B"],r["packet_B"]) for r in rows}
        require(len(keys) == len(rows), "duplicate exact case")
        require(all(r["warm_rounds"] == (1 if name == "smoke" else 4) for r in rows), "window round count")
        results[name] = rows
    return results


def sanitize_receipts(receipts):
    """Redact device identity, addresses, absolute clocks, and raw byte content from local receipts."""
    windows = []
    reference = None
    for kind, receipt in receipts:
        require(receipt["passed"] is True and receipt["direct_after"] == "0\n", "unconfirmed EDMA or relay window")
        identity = tuple(receipt["first"][k] for k in ("hostname", "boot_id", "pci", "sdk", "device_files",
                                                       "driver_srcversion"))
        if reference is None:
            reference = identity
        require(reference == identity, "device, SDK or driver mismatch across windows")
        cases = []
        for raw in receipt["cases"]:
            route, direction, total, packet = (raw[k] for k in ("route", "flow", "total", "packet"))
            require(raw["passed"] is True and raw["retained"] is False and raw["rc"] == 0 and
                    all(raw["pre"]["devices"][pd]["issued_by_queue"] == raw["post"]["devices"][pd]["issued_by_queue"]
                        for pd in ("0", "1")), "retirement or queue delta")
            require(raw["rounds"] == len(raw["round_metrics"]), "missing independent metric")
            ranks = domains(direction)
            events = iter(raw["events"])
            output = []
            for index, metrics in enumerate(raw["round_metrics"]):
                calls = [next(events) for _ in range(len(ranks) * (total // packet))]
                returned, verified = next(events), next(events)
                prefix = f"round-{index}/"
                expected = {prefix+f"pd{pd}/{name}.bin" for pd in ranks for name in NAMES}
                actual = {name for name in raw["raw"] if name.startswith(prefix)}
                require(actual == expected and all(re.fullmatch("[0-9a-f]{64}",raw["raw"][name]) for name in expected),
                        "raw capture receipt coverage")
                require([r["event"] for r in calls] == ["latency_call"]*len(calls) and
                        returned["event"] == "latency_return" and verified["event"] == "latency_verified" and
                        all(r["round"] == index and r["owner"] == raw["pid"] and
                            r["generation"] == returned["generation"] for r in [*calls, returned, verified]) and
                        all(r["bytes"] == packet and r["destination_pd"] == 1-r["source_pd"] for r in calls),
                        "receipt event ordering or extent")
                dispatch = returned["dispatch_ns"]
                require(metrics["api_shared_ns"] == max(r["end_ns"] for r in calls)-min(r["start_ns"] for r in calls) and
                        metrics["dispatch_shared_ns"] == returned["joined_ns"]-dispatch and
                        metrics["verified_ns"] == verified["completed_ns"]-dispatch and
                        metrics["payload_bytes"] == total*len(ranks), "receipt interval discrepancy")
                output.append(dict(calls=[[r["source_pd"],r["offset"],r["start_ns"]-dispatch,r["end_ns"]-dispatch]
                                          for r in calls], joined_ns=returned["joined_ns"]-dispatch,
                                   verified_ns=verified["completed_ns"]-dispatch, raw_files=len(expected),
                                   raw_B=len(expected)*(total+8192)))
            final = next(events)
            require(final["event"] == "latency_pass" and final["owner"] == raw["pid"] and
                    final["generation"] == returned["generation"] and final["released_regions"] == 2*len(ranks) and
                    next(events,None) is None and len(raw["raw"]) == len(output)*4*len(ranks), "final receipt inventory")
            cases.append(dict(route=route,direction=direction,total_B=total,packet_B=packet,rounds=output))
        windows.append(dict(kind=kind,cases=cases))
    document = dict(schema=1,scope="same-card-hbm-persistent-workers-direct-disabled",windows=windows)
    replay(document)
    return document


def self_test(data):
    require(bool(replay(data)), "empty data")
    for field,replacement in (("raw_files",0),("joined_ns",0),("calls",[])):
        wrong = deepcopy(data)
        wrong["windows"][0]["cases"][0]["rounds"][0][field] = replacement
        try:
            replay(wrong)
        except ValueError:
            continue
        raise RuntimeError(f"mutated {field} accepted")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=DATA)
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--smoke-receipt",type=Path)
    parser.add_argument("--study-receipt",type=Path)
    args = parser.parse_args()
    if args.smoke_receipt or args.study_receipt:
        document = sanitize_receipts((name,json.loads(path.read_bytes()))
                                     for name,path in (("smoke",args.smoke_receipt),("study",args.study_receipt)) if path)
        print(json.dumps(document,indent=2))
    else:
        document = json.loads(args.data.read_bytes())
        if args.self_test:
            self_test(document)
        print(json.dumps(replay(document),indent=2))


if __name__ == "__main__":
    main()
