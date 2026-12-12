#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check relative timing and completion counts for the same-card HBM peer study."""

from argparse import ArgumentParser
from copy import deepcopy
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs/research/sse11.json"
SCOPE = "K200 same-card HBM persistent workers"
PUBLIC_SOURCES = ("runtime/transport/latency10.cpp", "tensor/kl1_fabric9/fabric.cpp")
FLOWS = {"01": (0,), "10": (1,), "duplex": (0, 1)}
SHAPES = ((4096, 4096), (32768, 4096), (32768, 32768))
RELAY_SHAPES = (("01", 4, 4), ("01", 4096, 4096),
                ("duplex", 32768, 4096), ("duplex", 32768, 32768))
CAPTURES = ("source-in", "destination-in", "source-out", "destination-out")
ACK = re.compile(r"\[xpu_([01])\] P2P direct ok src=(0x[0-9a-f]+) dst=(0x[0-9a-f]+) "
                 r"sz=(0x[0-9a-f]+) cycles=([0-9]+)\s*$")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def digest(content):
    return sha256(content).hexdigest()


def exact_cases(phase):
    route = {"off": "edma", "direct": "direct"}[phase]
    cases = {(route, flow, total, packet) for flow in FLOWS for total, packet in SHAPES}
    if phase == "off":
        cases.update(("host", *shape) for shape in RELAY_SHAPES)
    return cases


def expected_calls(flow, total, packet):
    return [(pd, offset) for pd in FLOWS[flow] for offset in range(0, total, packet)]


def replay(data):
    require(data["schema"] == 1 and data["scope"] == SCOPE and data["tier"] == "HBM", "study scope")
    require(set(data["source_sha256"]) == set(PUBLIC_SOURCES) and
            all(re.fullmatch("[0-9a-f]{64}", value) for value in data["source_sha256"].values()), "source identity")
    require(len(data["windows"]) == 2, "two comparison windows")
    results = {}
    for window in data["windows"]:
        phase = window["phase"]
        require(phase in ("off", "direct") and phase not in results, "window phase")
        require(window["direct_restored"] is True and window["compute_queue_delta"] == [0, 0], "retirement")
        inventory = exact_cases(phase)
        rows = []
        for case in window["cases"]:
            route, flow, total, packet = shape = tuple(case[name] for name in ("route", "flow", "total_B", "packet_B"))
            require(shape in inventory, "missing, duplicate or unexpected case")
            inventory.remove(shape)
            calls_expected = expected_calls(flow, total, packet)
            lane_count = len(FLOWS[flow])
            require(len(case["rounds"]) == 5 and case["released_regions"] == 2 * lane_count, "rounds or leases")
            samples = []
            for batch in case["rounds"]:
                joined, capture = batch["joined_ns"], batch["capture_ns"]
                require(type(joined) is int and type(capture) is int and 0 < joined < capture,
                        "worker join and fenced capture ordering")
                require(batch["captures_checked"] == 4 * lane_count, "allocation capture inventory")
                prior = {}
                ticks = []
                for call, (pd, offset) in zip(batch["calls"], calls_expected, strict=True):
                    src, pos, start, end, poll = call
                    require((src, pos) == (pd, offset) and all(type(v) is int for v in (src, pos, start, end)) and
                            prior.get(pd, 0) <= start < end <= joined, "sequence or SDK call interval")
                    require((type(poll) is int and poll > 0) if route == "direct" else poll is None,
                            "SSE acknowledgement inventory")
                    if poll is not None:
                        ticks.append(poll)
                    prior[pd] = end
                shared_api = max(prior.values()) - min(call[2] for call in batch["calls"])
                samples.append(dict(api_ns=shared_api, joined_ns=joined, capture_ns=capture,
                                    acknowledgements=len(ticks), host_poll_ticks=ticks))
            warm = samples[1:]
            warm_ticks = [tick for row in warm for tick in row["host_poll_ticks"]]
            rows.append(dict(route=route, flow=flow, total_B=total, packet_B=packet, cold=samples[0], warm_rounds=len(warm),
                             calls_per_round=len(calls_expected), bytes_per_round=total * lane_count,
                             warm_median_ns={k: median(row[k] for row in warm) for k in ("api_ns", "joined_ns", "capture_ns")},
                             warm_api_range_ns=[min(row["api_ns"] for row in warm), max(row["api_ns"] for row in warm)],
                             sse_acknowledgements=sum(row["acknowledgements"] for row in samples),
                             warm_host_poll_ticks=([min(warm_ticks), median(warm_ticks), max(warm_ticks)] if warm_ticks else []),
                             captures_checked=sum(batch["captures_checked"] for batch in case["rounds"])))
        require(not inventory, "incomplete comparison window")
        results[phase] = dict(cases=len(rows), rounds=5 * len(rows), api_calls=5 * sum(r["calls_per_round"] for r in rows),
                              sse_acknowledgements=sum(r["sse_acknowledgements"] for r in rows),
                              captures_checked=sum(r["captures_checked"] for r in rows), measurements=rows)
    return results


@lru_cache
def capture_hashes(generation, pd, total, index):
    """Regenerate exact guarded payloads when extracting the local receipts."""
    if pd:
        generation ^= 0x4DC32DB874BC4132
    mask = 0xFFFFFFFF
    state = (0x314155F3 ^ (generation & mask) ^ (generation >> 32) ^ total ^
             (0x9E3779B9 * (index + 1) & mask) ^ 0x85EBCA6B ^ pd)
    src = bytearray(total + 8192)
    for i in range(len(src)):
        state = (state * 1664525 + 1013904223) & mask
        src[i] = state >> 24
    dst = src.translate(bytes(range(255, -1, -1)))
    return tuple(map(digest, (src, dst, src, dst[:4096] + src[4096:-4096] + dst[-4096:])))


def idle(snapshot, baseline):
    require(all(snapshot[key] == baseline[key] for key in ("hostname", "boot_id", "kernel", "pci", "driver_srcversion")),
            "measured driver and device identity changed")
    require(snapshot["compute_holders"] == [] and snapshot["p2p_stub"] == "0" and snapshot["services"] == baseline["services"],
            "retirement health or service state changed")
    require(set(snapshot["devices"]) == {"0", "1"}, "two device domains required")
    for pd, observed in snapshot["devices"].items():
        require(observed["state"] == "RUNNING" and observed["error"] == "no error" and observed["resets"] == 0 and
                not observed["sessions"] and observed["hbm_pages"] == 0 and
                observed["issued_by_queue"] == baseline["devices"][pd]["issued_by_queue"], "device health or compute issue delta")


def extract_case(raw, baseline, generation):
    route, flow, total, packet = (raw[key] for key in ("route", "flow", "total", "packet"))
    ranks = FLOWS[flow]
    slots = expected_calls(flow, total, packet)
    require(raw["passed"] is True and raw["rc"] == 0 and raw["retained"] is False and raw["rounds"] == 5,
            "case failed to complete")
    for state in ("pre", "post"):
        idle(raw[state], baseline)
    require(len(raw["round_metrics"]) == 5 and len(raw["raw"]) == 20 * len(ranks), "receipt inventory")
    events = iter(raw["events"])
    acks = iter(raw.get("sse", []))
    rounds, extents = [], {}
    for index, metrics in enumerate(raw["round_metrics"]):
        calls = [next(events) for _ in slots]
        returned, captured = next(events), next(events)
        require([record["event"] for record in calls] == ["latency_call"] * len(slots) and
                returned["event"] == "latency_return" and captured["event"] == "latency_verified" and
                all(r["round"] == index and r["owner"] == raw["pid"] and r["generation"] == generation
                    for r in [*calls, returned, captured]), "worker event order or owner drift")
        dispatch = returned["dispatch_ns"]
        joined = returned["joined_ns"] - dispatch
        completed = captured["completed_ns"] - dispatch
        first, last = min(r["start_ns"] for r in calls), max(r["end_ns"] for r in calls)
        require((first, last) == (returned["first_ns"], returned["last_ns"]) and
                (last - first, joined, completed, len(ranks) * total) == tuple(metrics[key] for key in
                    ("api_shared_ns", "dispatch_shared_ns", "verified_ns", "payload_bytes")), "receipt interval discrepancy")
        matched = {}
        for _ in slots if route == "direct" else ():
            ack = next(acks)
            record = ACK.search(ack["raw"])
            require(record is not None, "direct success record required")
            key = (int(record[1]), *(int(record[i], 16) for i in (2, 3, 4)))
            ticks = int(record[5])
            require(key not in matched and ticks == ack["host_poll_cycles"], "duplicate or inconsistent driver acknowledgement")
            matched[key] = ticks
        relative_calls = []
        for call, (pd, offset) in zip(sorted(calls, key=lambda r: (r["source_pd"], r["offset"])), slots, strict=True):
            src, dst = (int(call[key], 16) for key in ("source_addr", "destination_addr"))
            base = (src - offset, dst - offset)
            require((call["source_pd"], call["destination_pd"], call["offset"], call["bytes"]) ==
                    (pd, 1 - pd, offset, packet) and min(base) >= 4096 and all(addr % 4096 == 0 for addr in base) and
                    extents.setdefault(pd, base) == base, "peer copy outside its persistent extent")
            key = (pd, src, dst, packet)
            require(route != "direct" or key in matched, "driver acknowledgement does not identify the copy")
            ticks = matched.pop(key) if route == "direct" else None
            relative_calls.append([pd, offset, call["start_ns"] - dispatch, call["end_ns"] - dispatch, ticks])
        require(not matched, "unmatched driver acknowledgement")
        for pd in ranks:
            for name, digest_expected in zip(CAPTURES, capture_hashes(generation, pd, total, index), strict=True):
                require(raw["raw"][f"round-{index}/pd{pd}/{name}.bin"] == digest_expected,
                        "captured source, destination, payload or guards differ from regenerated bytes")
        rounds.append(dict(joined_ns=joined, capture_ns=completed, calls=relative_calls, captures_checked=4 * len(ranks)))
    bases = sorted(addr for pair in extents.values() for addr in pair)
    require(all(b - a >= total + 8192 for a, b in zip(bases, bases[1:])), "overlapping captured allocations")
    final = next(events)
    require(final["event"] == "latency_pass" and final["owner"] == raw["pid"] and final["generation"] == generation and
            final["released_regions"] == 2 * len(ranks) and next(events, None) is None and next(acks, None) is None,
            "final lease, event or acknowledgement inventory")
    return dict(route=route, flow=flow, total_B=total, packet_B=packet, released_regions=final["released_regions"], rounds=rounds)


def extract(evidence):
    """Validate local, identity-bearing receipts and emit only aggregate-safe fields."""
    windows = []
    pins = {name: digest((ROOT / name).read_bytes()) for name in PUBLIC_SOURCES}
    previous = None
    for phase in ("off", "direct"):
        folder = evidence / ("latency11" + phase)
        manifest, receipt, build = (read(folder / name) for name in ("manifest.json", "receipt.json", "build.json"))
        require(receipt["passed"] is True and receipt["direct_after"] == "0\n" and receipt["phase"] == manifest["phase"] == phase,
                "window failure or direct flag restoration")
        require(manifest["inputs"] == pins and build == receipt["files"] and
                all(re.fullmatch("[0-9a-f]{64}", value) for value in build.values()), "source or build pin mismatch")
        first = receipt["first"]
        expected = manifest["expected"]
        generation = int(digest(expected["boot_id"].encode())[:15], 16)
        require(generation == manifest["generation"] and first["sdk"] == expected["sdk"] and
                first["device_files"] == expected["device_files"], "platform identity")
        identity = [first[key] for key in ("hostname", "boot_id", "kernel", "pci", "driver_srcversion", "sdk", "device_files")]
        require(previous is None or previous == (identity, build), "comparison windows differ in platform or build identity")
        previous = (identity, build)
        idle(receipt["final"], first)
        order = [(c["route"], c["flow"], c["total"], c["packet"]) for c in manifest["cases"]]
        require(len(order) == len(set(order)) and set(order) == exact_cases(phase), "manifest case inventory")
        for spec, raw in zip(manifest["cases"], receipt["cases"], strict=True):
            require(all(spec[key] == raw[key] for key in ("id", "route", "flow", "total", "packet", "rounds")), "case manifest drift")
        windows.append(dict(phase=phase, direct_restored=True, compute_queue_delta=[0, 0],
                            cases=[extract_case(raw, first, generation) for raw in receipt["cases"]]))
    data = dict(schema=1, scope=SCOPE, tier="HBM", source_sha256=pins, windows=windows)
    replay(data)
    return data


def self_test(data):
    results = replay(data)
    for phase, expected in (("off", (13, 65, 300, 0, 360)), ("direct", (9, 45, 200, 200, 240))):
        require(tuple(results[phase][key] for key in ("cases", "rounds", "api_calls", "sse_acknowledgements",
                                                     "captures_checked")) == expected, "study inventory changed")
    for phase, field, replacement in ((1, "calls", [[0, 0, 0, 1, None]]),
                                       (0, "calls", [[0, 0, 0, 1, 12]]),
                                       (1, "calls", [[0, 4096, 0, 1, 12]]),
                                       (1, "joined_ns", 0), (0, "capture_ns", 1), (0, "captures_checked", 3)):
        invalid = deepcopy(data)
        invalid["windows"][phase]["cases"][0]["rounds"][0][field] = replacement
        try:
            replay(invalid)
        except ValueError:
            continue
        raise ValueError(f"negative control accepted: {field}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--extract", type=Path, metavar="LOCAL_EVIDENCE")
    action.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    try:
        if args.extract:
            print(json.dumps(extract(args.extract), separators=(",", ":")))
        else:
            data = read(args.data)
            if args.self_test:
                self_test(data)
            print(json.dumps(replay(data), indent=2))
    except (KeyError, OSError, TypeError, ValueError, StopIteration) as exc:
        parser.exit(1, f"SSE evidence rejected: {exc or 'receipt ended early'}\n")


if __name__ == "__main__":
    main()
