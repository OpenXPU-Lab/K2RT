#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute the bounded Direct SSE study from sanitized per-packet records."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
FLOWS = ("01", "10", "duplex")
PACKETS = (1, 4, 16)
PHASES = ("prepared", "remove_stock", "insert_candidate", "candidate_ready", "trial",
          "drained", "remove_candidate", "restore_stock", "stock_ready", "stock_verified")
MODULE_HASHES = (
    "8bf1673a100b9ed9c35e4773f04fb4066054812cf9bd5a4a1ee56f29489fe83d",
    "41f64dfdf112df7edbe0f42319e7b1ea3b1f917d5f4dd322e4b6751e5ae80069",
)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def poll_action(elapsed_us, *, short_poll, reschedule):
    """Return a scheduling action for an incomplete transfer."""
    if short_poll and not reschedule and elapsed_us < 20:
        return ("relax",)
    if short_poll and elapsed_us < 250:
        return ("sleep_us", 10, 25)
    return ("sleep_us", 10, 1000)


def completion_decision(value, *, expired, uncertain):
    """Model the completion contract independent of any I/O or driver code."""
    if uncertain:
        return "retained"
    if value == 1:
        return "complete"
    if value:
        return "hold-unexpected"
    return "hold-timeout" if expired else "pending"


def quantiles(values):
    ordered = sorted(values)
    middle = median(ordered)
    p95 = ordered[(95 * len(ordered) + 99) // 100 - 1]
    return [middle, p95]


def shape_order():
    for mode, block, sizes in (("edma", 0, (64, 128)), ("short", 0, (64, 128)), ("short", 1, (128, 64))):
        for size in sizes:
            for f in range(3):
                for p in range(3):
                    yield [mode, block, size * 1024, FLOWS[(block + f) % 3], PACKETS[(block + p) % 3]]


def check_window(data):
    need(data["schema"] == 1 and re.fullmatch("[0-9a-f]{64}", data["receipt_sha256"]), "SSE14 witness identity")
    window = data["window"]
    need(tuple(name for name, _ in window["events"]) == PHASES, "SSE14 transaction ordering")
    stamps = [t for _, t in window["events"]]
    need(stamps[0] == 0 and all(a < b for a, b in zip(stamps, stamps[1:])), "SSE14 relative window clock")
    need(window["operations"] == [["remove", 0], ["insert", 0], ["enumerate", 0]] * 2
         and window["leases"] == 2 and window["same_host_boot_sdk_devices_and_service"]
         and window["stock_revalidated"] and window["candidate_drained"], "SSE14 rollback witness")
    stock, candidate = (window["modules"][role] for role in ("stock", "candidate"))
    need((stock["sha256"], candidate["sha256"]) == MODULE_HASHES
         and window["loaded_srcversions"] == [stock["srcversion"], candidate["srcversion"], stock["srcversion"]],
         "SSE14 module identities")
    for module in (stock, candidate):
        need(all(re.fullmatch("[0-9a-f]{"+str(length)+"}", module[key]) for key, length in
                 (("sha256", 64), ("build_id", 40), ("srcversion", 23))), "SSE14 module seal")
    need(window["candidate_entry_flags"] == [0, 0, 0] and window["candidate_exit_flags"] == [0, 0, 0]
         and window["stock_exit_flags"] == [0, None, 0]
         and window["candidate_compute_queue_delta"] == [[0]*8, [0]*8]
         and all(s == [[True, 0, 0, 0], [True, 0, 0, 0]] for s in window["idle_barriers"])
         and len(window["idle_barriers"]) == 4, "SSE14 clean barriers and route restoration")
    return stamps


def check_round(row, mode, total, flow, packets, index, expectations):
    lanes = (0, 1) if flow == "duplex" else (int(flow[0]),)
    size = total // packets
    joined, verified, calls, acks, captures = row
    need(type(joined) is int and type(verified) is int and 0 < joined <= verified, "SSE14 round clock")
    expect = {(p, offset) for p in lanes for offset in range(0, total, size)}
    need(len(calls) == len(expect) and {(x[0], x[1]) for x in calls} == expect, "SSE14 packet coverage")
    for _, _, start, stop in calls:
        need(type(start) is int and type(stop) is int and 0 <= start < stop <= joined, "SSE14 packet clock")
    for pd in lanes:
        stream = sorted((c for c in calls if c[0] == pd), key=lambda c: c[1])
        need(all(a[3] <= b[2] for a, b in zip(stream, stream[1:])), "SSE14 in-lane completion order")
    if mode == "short":
        need(len(acks) == len(expect) and {(p, offset) for p, offset, _, _ in acks} == expect
             and all(exact == size and type(ticks) is int and ticks >= 0 for _, _, exact, ticks in acks),
             "SSE14 exact completion inventory")
    else:
        need(not acks, "unexpected Direct completion in the EDMA control")
    need(tuple(c[0] for c in captures) == lanes, "SSE14 capture lane inventory")
    for pd, *digests in captures:
        need(digests == expectations[total, pd, index], "SSE14 payload or allocation guard mismatch")
    active = max(c[3] for c in calls) - min(c[2] for c in calls)
    return ([active, joined, verified], [row[3] for row in acks], len(calls), len(captures) * 4, total * len(lanes))


def replay(data):
    clocks = check_window(data)
    expected = {}
    for total, pd, index, stamps in data["fixture_hashes"]:
        need((total, pd, index) not in expected and total in (65536, 131072) and pd in (0, 1)
             and 0 <= index < 5 and len(stamps) == 4 and all(re.fullmatch("[0-9a-f]{64}", x) for x in stamps)
             and stamps[0] == stamps[2] and len({stamps[0], stamps[1], stamps[3]}) == 3,
             "SSE14 independent byte fixture identity")
        expected[total, pd, index] = stamps
    need(len(expected) == 20, "SSE14 full reference inventory")
    cases = data["cases"]
    warm, totals = defaultdict(list), defaultdict(Counter)
    for case, shape in zip(cases, shape_order(), strict=True):
        need(case["shape"] == shape and case["flags"] == ([0, 0, 0] if shape[0] == "edma" else [1, 1, 0])
             and case["released"] == (4 if shape[3] == "duplex" else 2)
             and len(case["rounds"]) == 5, "SSE14 case setup and release")
        mode, _, total, flow, packets = shape
        group = totals[mode]
        group["cases"] += 1
        for i, r in enumerate(case["rounds"]):
            elapsed, ticks, calls, captures, payload = check_round(r, mode, total, flow, packets, i, expected)
            group.update(dict(rounds=1, calls=calls, acks=len(ticks), captures=captures, payload_bytes=payload))
            if i:
                warm[mode, total, flow, packets].append((elapsed, ticks))
    need(dict(totals["edma"]) == dict(cases=18, rounds=90, calls=840, acks=0, captures=480, payload_bytes=11796480)
         and dict(totals["short"]) == dict(cases=36, rounds=180, calls=1680, acks=1680, captures=960,
                                          payload_bytes=23592960), "SSE14 run totals")
    need(data["window"]["kmsg_sequenced_records"] == totals["short"]["acks"], "SSE14 kernel sequence coverage")
    stats = {}
    for (mode, total, flow, packets), samples in warm.items():
        need(len(samples) == (4 if mode == "edma" else 8), "SSE14 warm denominator")
        view = dict(rounds=len(samples))
        for j, name in enumerate(("api_ns", "dispatch_ns", "verified_ns")):
            view[name] = quantiles([times[j] for times, _ in samples])
        if mode == "short":
            all_ticks = [tick for _, ticks in samples for tick in ticks]
            view.update(poll_ticks=quantiles(all_ticks), poll_tick_samples=len(all_ticks))
        stats[mode, total, flow, packets] = view
    fields = ("api_ns", "dispatch_ns", "verified_ns")
    shapes = []
    shares = defaultdict(list)
    for size in (65536, 131072):
        for flow in FLOWS:
            for packets in PACKETS:
                key = size, flow, packets
                a, b = stats[("edma", *key)], stats[("short", *key)]
                shapes.append(dict(bytes_per_direction=size, flow=flow, packets=packets, edma=a, short=b))
                for f in fields:
                    for i, pct in enumerate(("p50", "p95")):
                        shares[f + "_" + pct].append((a[f][i]-b[f][i]) / a[f][i] * 100)
    changes = {key: dict(better=sum(x > 0 for x in values), shapes=len(values), minimum_percent=min(values),
                         median_percent=median(values), maximum_percent=max(values)) for key, values in shares.items()}
    return dict(routes=totals, comparison=changes, transaction_ns=clocks[-1],
                workload_ns=clocks[5]-clocks[4], rows=shapes)


def self_test():
    need(poll_action(19, short_poll=True, reschedule=False) == ("relax",)
         and poll_action(19, short_poll=True, reschedule=True) == ("sleep_us", 10, 25)
         and poll_action(20, short_poll=True, reschedule=False) == ("sleep_us", 10, 25)
         and poll_action(250, short_poll=True, reschedule=False) == ("sleep_us", 10, 1000)
         and poll_action(0, short_poll=False, reschedule=False) == ("sleep_us", 10, 1000), "SSE14 policy test")
    need(completion_decision(0, expired=False, uncertain=False) == "pending"
         and completion_decision(0, expired=True, uncertain=False) == "hold-timeout"
         and completion_decision(1, expired=False, uncertain=False) == "complete"
         and completion_decision(2, expired=False, uncertain=False) == "hold-unexpected"
         and completion_decision(1, expired=False, uncertain=True) == "retained", "SSE14 fault-hold test")
    good = [20, 30, [[0, 0, 10, 20]], [[0, 0, 65536, 50]], [[0, "a", "b", "a", "c"]]]
    fixtures = {(65536, 0, 0): ["a", "b", "a", "c"]}
    check_round(good, "short", 65536, "01", 1, 0, fixtures)
    for bad in ([20, 30, good[2], [], good[4]], [20, 30, good[2], good[3], [[0, "a", "b", "a", "e"]]],
                [20, 30, [[0, 0, 10, 21]], good[3], good[4]]):
        try:
            check_round(bad, "short", 65536, "01", 1, 0, fixtures)
        except ValueError:
            continue
        raise AssertionError("SSE14 malformed sample accepted")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", type=Path, default=ROOT / "docs/research/sse14.json")
    parser.add_argument("--summary", action="store_true", help="omit individual shape tables")
    args = parser.parse_args()
    self_test()
    report = replay(json.loads(args.data.read_bytes()))
    if args.summary:
        del report["rows"]
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
