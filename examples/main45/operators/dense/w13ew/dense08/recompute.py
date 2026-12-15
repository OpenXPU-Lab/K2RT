#!/usr/bin/env python3
"""Recompute Dense08 public statistics from its accompanying CSV files."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

SHAPES = {f"l{layer:02d}": (2048, 12288, 12288) for layer in (0, 2, 5, 6, 26, 38)}
DEVICE_TIMES = ("encode_ns", "upload_ns", "dispatch_ns", "download_ns")


def require(condition, label):
    if not condition:
        raise ValueError(label)


def schedule():
    rows = []

    def add(role, step, phase, order):
        waits = order.count("P") + order.count("B")
        rows.append({"event": len(rows), "role": role, "step": step, "phase": phase,
                     "order": order, "launches": 2 * waits + order.count("P"), "waits": waits})

    for phase, order in (("probe", "AP"), ("precision", "AB")):
        for step in (1, 2, 3):
            for role in SHAPES:
                add(role, step, phase, order)
    for role in SHAPES:
        add(role, 1, "warm", "AB")
    for rep in range(4):
        for step in (1, 2, 3):
            for slot, role in enumerate(SHAPES):
                add(role, step, "hot", "ABBA" if (rep + slot) % 2 == 0 else "BAAB")
    return rows


def table(folder, name):
    with (folder / f"{name}.csv").open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def emit(folder, name, items):
    with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def describe(values):
    data = sorted(values)
    return {"n": len(data), "min_ns": data[0], "median_ns": median(data),
            "p95_ns": data[(95 * len(data) + 99) // 100 - 1], "max_ns": data[-1]}


def compute(folder):
    events = table(folder, "events")
    calls = table(folder, "calls")
    accuracy = table(folder, "accuracy")
    pairs = []
    idx = 0
    h2d_bytes = d2h_bytes = 0
    for event, expected in zip(events, schedule(), strict=True):
        require(all(event[key] == str(value) for key, value in expected.items()), "event schedule")
        require(int(event["active_launches"]) == expected["launches"] and int(event["peer_launches"]) == 0,
                "physical launch ledger")
        require(event["guard_files_equal"] == "6", "canary count")
        k, logical_n, npad = SHAPES[event["role"]]
        xbytes = ((k // 256 * 292) + 63) & ~63
        phase = event["phase"]
        ybytes = npad * 4
        local = []
        for slot, arm in enumerate(event["order"]):
            call = calls[idx]
            idx += 1
            require(call["event"] == event["event"] and int(call["slot"]) == slot and call["arm"] == arm
                    and call["phase"] == phase and call["role"] == event["role"] and call["step"] == event["step"],
                    "call order")
            wall = int(call["wall_ns"])
            require(wall > 0, "positive wall interval")
            local.append(wall)
            if arm == "A":
                require(all(call[name] == "" for name in DEVICE_TIMES)
                        and call["h2d_bytes"] == call["d2h_bytes"] == "0", "CPU fields")
            else:
                breakdown = [int(call[key]) for key in DEVICE_TIMES]
                require(min(breakdown) > 0 and sum(breakdown) == wall, "device time ledger")
                require((int(call["h2d_bytes"]), int(call["d2h_bytes"])) == (xbytes, ybytes), "device transfer ledger")
                h2d_bytes += xbytes
                d2h_bytes += ybytes
        if phase == "hot":
            for slot in (0, 2):
                order = event["order"][slot:slot + 2]
                by_arm = dict(zip(order, local[slot:slot + 2], strict=True))
                a, b = by_arm["A"], by_arm["B"]
                pairs.append({"role": event["role"], "step": int(event["step"]), "event": int(event["event"]),
                              "slot_start": slot, "order": order, "cpu4_ns": a, "k200_ns": b,
                              "k200_minus_cpu4_ns": b - a, "k200_vs_cpu4_pct": (b - a) * 100 / a})
    require(idx == len(calls) == 372 and len(pairs) == 144, "call or pair count")
    require({(a["role"], a["step"]) for a in accuracy} == {(r, str(s)) for r in SHAPES for s in (1, 2, 3)}
            and len(accuracy) == 18, "accuracy coverage")
    for a in accuracy:
        k, n, npad = SHAPES[a["role"]]
        require(int(a["p_words"]) == npad * k // 32 and int(a["y_words"]) == npad
                and int(a["logical_y_words"]) == n and int(a["p_zero_tail_words"]) == (npad - n) * k // 32
                and int(a["y_zero_tail_words"]) == npad - n and int(a["p_mismatch"]) == 0
                and int(a["ordered_probe_y_mismatch"]) == int(a["ordered_fused_y_mismatch"]) == 0
                and int(a["nonfinite"]) == 0, "accuracy check counts")
    summary = []
    for role in ("all", *SHAPES):
        for order in ("all", "AB", "BA"):
            group = [p for p in pairs if role in ("all", p["role"]) and order in ("all", p["order"])]
            require(len(group) == (24 if order == "all" else 12) * (6 if role == "all" else 1), "pair group")
            summary.append({"role": role, "order": order, "n": len(group),
                            "cpu4_median_ns": median(p["cpu4_ns"] for p in group),
                            "k200_median_ns": median(p["k200_ns"] for p in group),
                            "paired_delta_median_ns": median(p["k200_minus_cpu4_ns"] for p in group),
                            "paired_delta_median_pct": median(p["k200_vs_cpu4_pct"] for p in group),
                            "k200_faster": sum(p["k200_minus_cpu4_ns"] < 0 for p in group)})
    segments = []
    for role in ("all", *SHAPES):
        for phase in ("probe", "precision", "warm", "hot"):
            for arm in ("A", "P" if phase == "probe" else "B"):
                group = [c for c in calls if role in ("all", c["role"]) and c["phase"] == phase and c["arm"] == arm]
                for field in ("wall_ns", *DEVICE_TIMES) if arm != "A" else ("wall_ns",):
                    segments.append({"role": role, "phase": phase, "arm": arm, "interval": field,
                                     **describe([int(c[field]) for c in group])})
        for phase in ("probe", "precision", "warm", "hot"):
            group = [e for e in events if role in ("all", e["role"]) and e["phase"] == phase]
            for field in ("launch_api_ns", "wait_api_ns"):
                segments.append({"role": role, "phase": phase, "arm": "event", "interval": field,
                                 **describe([int(e[field]) for e in group])})
    counts = {"events": len(events), "calls": len(calls), "pairs": len(pairs),
              "launches": sum(int(e["launches"]) for e in events), "waits": sum(int(e["waits"]) for e in events),
              "guard_files": sum(int(e["guard_files_equal"]) for e in events),
              "h2d_bytes": h2d_bytes, "d2h_bytes": d2h_bytes,
              "k32_words": sum(int(a["p_words"]) for a in accuracy),
              "precision_y_words": sum(int(a["y_words"]) for a in accuracy)}
    return counts, pairs, summary, segments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--write", action="store_true", help="regenerate the three derived CSV files")
    args = parser.parse_args()
    counts, pairs, summary, segments = compute(args.directory)
    if args.write:
        for name, data in (("pairs", pairs), ("summary", summary), ("segments", segments)):
            emit(args.directory, name, data)
    print(json.dumps({"counts": counts, "hot": summary}, indent=2))


if __name__ == "__main__":
    main()
