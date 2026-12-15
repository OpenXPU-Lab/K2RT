#!/usr/bin/env python3
"""Recompute Dense11 public statistics from accompanying CSV files."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

FORMATS = {f"out-l{n:02d}": "Q4_K" for n in (2, 34, 38)} | {
    f"out-l{n:02d}": "Q6_K" for n in (0, 6, 9, 12, 24, 25, 36)}
DEVICE_TIMES = ("encode_ns", "upload_ns", "dispatch_ns", "download_ns")


def require(condition, label):
    if not condition:
        raise ValueError(label)


def schedule():
    rows = []

    def add(role, step, phase, order):
        waits = order.count("B")
        fmt = FORMATS[role]
        rows.append({"event": len(rows), "role": role, "format": fmt, "step": step, "phase": phase,
                     "order": order, "launches": (3 if fmt == "Q4_K" else 2) * waits, "waits": waits})

    for slot, role in enumerate(FORMATS):
        for step in (1, 2, 3):
            add(role, step, "precision", "AB")
        add(role, 1, "warm", "AB")
        for rep in (0, 1):
            for step in (1, 2, 3):
                add(role, step, "hot", "ABBA" if (rep + slot) % 2 == 0 else "BAAB")
    return rows


def table(folder, name):
    with (folder / f"{name}.csv").open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def emit(folder, name, items):
    with (folder / f"{name}.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(items[0]), lineterminator="\n")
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
    pairs_per_role = 12
    pairs = []
    idx = 0
    h2d_bytes = d2h_bytes = 0
    for event, expected in zip(events, schedule(), strict=True):
        require(all(event[key] == str(value) for key, value in expected.items()), "event schedule")
        require(int(event["active_launches"]) == expected["launches"] and int(event["peer_launches"]) == 0,
                "physical launch ledger")
        require(int(event["guard_files_equal"]) == 5, "canary count")
        q6 = event["format"] == "Q6_K"
        require(int(event["as_words"]) == (256 if q6 else 0), "AS coverage")
        require(0 <= int(event["as_different_words"]) <= int(event["as_words"]), "AS comparison")
        xbytes = 16384 if q6 else 4672
        phase = event["phase"]
        ybytes = 8192
        local = []
        for slot, arm in enumerate(event["order"]):
            call = calls[idx]
            idx += 1
            require(call["event"] == event["event"] and int(call["slot"]) == slot and call["arm"] == arm
                    and call["phase"] == phase and call["role"] == event["role"] and call["step"] == event["step"]
                    and call["format"] == event["format"]
                    and call["y_words"] == "2048" and call["gold_different_words"] == "0",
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
                pairs.append({"role": event["role"], "format": event["format"], "step": int(event["step"]), "event": int(event["event"]),
                              "slot_start": slot, "order": order, "cpu4_ns": a, "k200_ns": b,
                              "k200_minus_cpu4_ns": b - a, "k200_vs_cpu4_pct": (b - a) * 100 / a})
    require(idx == len(calls) == 320 and len(pairs) == len(FORMATS) * pairs_per_role, "call or pair count")
    require({(a["role"], a["step"]) for a in accuracy} == {(r, str(s)) for r in FORMATS for s in (1, 2, 3)}
            and len(accuracy) == len(FORMATS) * 3, "accuracy coverage")
    for a in accuracy:
        p_words = 262144 if a["format"] == "Q4_K" else 0
        retained = p_words if a["step"] == "1" else 0
        require(int(a["p_words_read"]) == p_words and int(a["p_words_retained"]) == retained
                and int(a["y_words"]) == 2048 and a["format"] == FORMATS[a["role"]]
                and int(a["nonfinite"]) == 0
                and 0 <= int(a["ordered_y_mismatch"]) <= (2048 if a["format"] == "Q6_K" else 0),
                "accuracy check counts")
    summary = []
    scope = ("Q4_K", "Q6_K", *FORMATS)
    for role in scope:
        for order in ("all", "AB", "BA"):
            group = [p for p in pairs if role in (p["role"], p["format"])
                     and order in ("all", p["order"])]
            nroles = sum(role in (key, fmt) for key, fmt in FORMATS.items())
            require(len(group) == pairs_per_role * nroles // (1 if order == "all" else 2), "pair group")
            summary.append({"role": role, "order": order, "n": len(group),
                            "cpu4_median_ns": median(p["cpu4_ns"] for p in group),
                            "k200_median_ns": median(p["k200_ns"] for p in group),
                            "paired_delta_median_ns": median(p["k200_minus_cpu4_ns"] for p in group),
                            "paired_delta_median_pct": median(p["k200_vs_cpu4_pct"] for p in group),
                            "k200_faster": sum(p["k200_minus_cpu4_ns"] < 0 for p in group)})
    segments = []
    for role in scope:
        for phase in ("precision", "warm", "hot"):
            for arm in ("A", "B"):
                group = [c for c in calls if role in (c["role"], c["format"])
                         and c["phase"] == phase and c["arm"] == arm]
                for field in ("wall_ns", *DEVICE_TIMES) if arm != "A" else ("wall_ns",):
                    segments.append({"role": role, "phase": phase, "arm": arm, "interval": field,
                                     **describe([int(c[field]) for c in group])})
        for phase in ("precision", "warm", "hot"):
            group = [e for e in events if role in (e["role"], e["format"])
                     and e["phase"] == phase]
            for field in ("launch_api_ns", "wait_api_ns"):
                segments.append({"role": role, "phase": phase, "arm": "event", "interval": field,
                                 **describe([int(e[field]) for e in group])})
    counts = {"events": len(events), "calls": len(calls), "pairs": len(pairs),
              "launches": sum(int(e["launches"]) for e in events), "waits": sum(int(e["waits"]) for e in events),
              "guard_files": sum(int(e["guard_files_equal"]) for e in events),
              "h2d_bytes": h2d_bytes, "d2h_bytes": d2h_bytes,
              "p_words_read": sum(int(a["p_words_read"]) for a in accuracy),
              "p_words_retained": sum(int(a["p_words_retained"]) for a in accuracy),
              "precision_y_words": sum(int(a["y_words"]) for a in accuracy),
              "as_words": sum(int(e["as_words"]) for e in events),
              "as_different_words": sum(int(e["as_different_words"]) for e in events)}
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
