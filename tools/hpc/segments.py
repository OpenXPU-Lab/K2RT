# SPDX-License-Identifier: Apache-2.0
"""Recompute the D32 compact and D128 striped segment ledger offline."""

from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path
from statistics import median

from .evidence import PAGED, canonical, ishash, numbers, require, telemetry
from .replay import interval
from .rounds import IMAGES as ROUND_IMAGES


PUBLISHED = "5b0a15bab07d57f3464dbb134dad22aac8d19b269e1bf6787187fe38531275e1"
IMAGES = {
    "d32": {"old-split": PAGED["split"], "old-merge": PAGED["merge"],
            "split": "074a1add02edcf7dc04fabfedc54e761653f46907b0e9739c6f35c4cce5b11be",
            "merge": "7c2460a1072224b68f62bdae0051a55b96968ba3805f0f5699ce35c4357802fd"},
    "shards": {"original-dot": ROUND_IMAGES["dot"]["dot"], "original-merge": ROUND_IMAGES["dot"]["merge"],
               "split": "f1f8e61f4ed315d14d3c02334edcd4c7e66a47ef1cce2089559a076d154847c3",
               "merge": "e9184e5f2c3e4edf627e6402f5fdf3c31f54ec27e54181737cc65d69d59879a6"},
}
# queries, query heads, KV heads, context, physical pages, paging; positive visible lengths;
# exact masked and poisoned outputs in the family's contract units.
D32 = {
    "smoke": ([2, 1, 1, 17, 3, 1], [0, 17], 224, 0),
    "poison": ([4, 4, 2, 37, 6, 1], [0, 16, 17, 37], 128, 96),
    "bad-page": ([3, 1, 1, 33, 5, 1], [0, 32, 33], 320, 32),
    "bad-length": ([17, 1, 1, 17, 3, 1], [0] * 16 + [17], 2144, 32),
    "tail4099": ([1, 1, 1, 4099, 271, 1], [4099], 96, 0),
    "tail16381": ([2, 1, 1, 16381, 1055, 0], [16, 16381], 192, 0),
    "k4096": ([4, 4, 1, 4096, 269, 1], [0, 4094, 4095, 4096], 128, 0),
    "optdigits": ([8, 1, 1, 8, 2, 1], [8] * 8, 768, 0),
}
D128 = {name: ([3, 4, 2, 35, 6, 1], [0, 16, 35], 4, invalid)
        for name, invalid in (("diag", 0), ("poison", 3), ("bad-page", 4), ("bad-length", 4))}
D128.update({name: ([1, h, 1, 2048, 135, 1], [visible], 4 - h, 0)
             for name, h, visible in (("one", 1, 1824), ("hold-one", 1, 1863), ("four", 4, 1823), ("hold-four", 4, 1864))})


def windows():
    tails = ("tail4099", "tail16381")
    return {
        "window-01": ("d32", "diagnostic", {(case, 0) for case in ("smoke", "poison", "bad-page", "bad-length")}),
        "window-02": ("d32", "screen", {(case, 0) for case in tails}),
        "window-03": ("d32", "screen", {("k4096", 0), ("optdigits", 0)}),
        "window-04": ("d32", "confirm", {(case, pd) for case in tails for pd in (0, 1)}),
        "window-05": ("shards", "diagnostic", {(case, 0) for case in ("diag", "poison", "bad-page", "bad-length")}),
        "window-06": ("shards", "screen", {(case, 0) for case in ("one", "hold-one", "four", "hold-four")}),
    }


def check_accuracy(c, kind, masked, invalid):
    heads = c["shape"][0] * 4
    for arm, row in c["accuracy"].items():
        if kind == "shards":
            finite = heads - masked - invalid
            errors = row["per_head_relative_l2"]
            numbers(errors, finite, 0.001)
            numbers([row["max_abs"]], 1, 3e-5)
            require(row["masked_heads"] == masked and row["invalid_heads"] == invalid, "D128 mask and invalid heads")
        else:
            errors = row["relative_l2_by_finite_nonzero_head"]
            require(len(errors) <= heads - (masked + invalid) // 32, "D32 finite head coverage")
            numbers(errors, len(errors), 0.001)
            numbers([row["max_abs"]], 1, row["max_allowed"])
            require(row["max_allowed"] <= 0.001 and row["masked_words"] == masked and row["poison_words"] == invalid,
                    "D32 mask, poison and accuracy limit")
        require(row["max_relative_l2"] == max(errors, default=0.0), "relative L2 summary")
        if c["outputs"][arm]["output"] == c["outputs"]["A"]["output"]:
            require(row == c["accuracy"]["A"], "equal-output numeric result differs")


def check_case(c):
    kind, label, stage, pd = c["kind"], c["sample"], c["stage"], c["pd"]
    shape, visible, masked, invalid = (D32 if kind == "d32" else D128)[label]
    require(c["shape"] == shape and c["visible"] == visible and type(pd) is int and pd in (0, 1), "geometry or owner")
    require(c["images"] == IMAGES[kind] and all(map(ishash, (c["proof"], c["reference"], *c["inputs"])))
            and len(c["inputs"]) == 4, "executable or oracle identity")
    arms = set(c["first"])
    require(len(arms) == len(c["first"]) and arms == set(c["routes"]) == set(c["outputs"]) == set(c["accuracy"]), "arm inventory")
    if kind == "d32":
        shift = 4 if label.startswith("tail") else 2
        plans = {"A": [shift, 0], "B": [shift, 1], "C": [shift + 1, 1], "D": [shift + 2, 1], "E": [6, 1]}
        require((stage == "diagnostic" and arms == set("ABE")) or (stage != "diagnostic" and arms == set("ABCD")), "D32 arm selection")
    else:
        shift = 6 if label in ("one", "hold-one") else 4
        plans = dict(A=[shift, 0], B=[shift, 4], C=[shift, 8])
        require(arms == set(plans) and stage != "confirm", "striped candidate only screened")
    for arm in arms:
        require(c["routes"][arm] == plans[arm], "segment count or layout")
        out = c["outputs"][arm]
        require(set(out) == {"scratch", "canonical_scratch", "output", "scratch_bytes", "output_bytes"}
                and all(ishash(out[name]) for name in ("scratch", "canonical_scratch", "output")), "readback evidence")
        row, heads = shape[:2]
        assigned, modifier = plans[arm]
        records = (row * (heads if modifier else 4) if kind == "d32" else row * heads) << assigned
        require(out["scratch_bytes"] == records * (192 if kind == "d32" else 576)
                and out["output_bytes"] == row * 4 * (128 if kind == "d32" else 512), "readback extent")
    for arm in ("AB" if kind == "d32" else "ABC"):
        require(all(c["outputs"][arm][key] == c["outputs"]["A"][key] for key in ("canonical_scratch", "output")),
                "strict ordered state or output changed")
    check_accuracy(c, kind, masked, invalid)


def measure(c):
    check_case(c)
    telemetry(c)
    first, rounds, stage = c["first"], c["rounds"], c["stage"]
    require(type(rounds) is int and rounds == {"diagnostic": 0, "screen": 6, "confirm": 24}[stage], "warm round inventory")
    trials = c["trials"]
    require(len(trials) == (rounds + 1) * len(first) and c["readbacks"] == 2 * len(trials), "protected readback inventory")
    require(c["pose"] == {"engine": "cl", "exclusive": True, "guarded": True, "fresh_sentinels": True,
                           "idle_before": [True, True], "idle_after": [True, True], "retired": [True, True]}, "device posture")
    begin, end = c["issued_before"], c["issued_after"]
    require(len(begin) == len(end) == 2, "physical domains")
    for pd, (start, stop) in enumerate(zip(begin, end, strict=True)):
        require(len(start) == len(stop) == 8 and all(type(a) is type(b) is int and 0 <= a <= b for a, b in zip(start, stop, strict=True)),
                "physical queue counters")
        require(sum(stop) - sum(start) == (2 * len(trials) if pd == c["pd"] else 0), "physical queue delta")
    previous, data = 0, []
    for number in range(rounds + 1):
        order = first if not number or number % 2 else first[::-1]
        timings = {}
        actual = trials[number * len(first):(number + 1) * len(first)]
        for arm, (row, name, start, duration, submit, wait, launches, waits, transfer) in zip(order, actual, strict=True):
            require(row == number and name == arm and all(type(x) is int for x in (row, start, duration, submit, wait, launches, waits, transfer))
                    and start >= previous and duration >= submit + wait > 0 and min(submit, wait) >= 0
                    and (launches, waits, transfer) == (2, 1, 0), "resident timing and commands")
            timings[arm] = duration
            previous = start + duration
        if number:
            data.append(timings)
    out = dict(id=c["id"], case=c["sample"], pd=c["pd"], stage=stage, rounds=rounds, ns={}, ratios={})
    if data:
        out["ns"] = {arm: median(r[arm] for r in data) for arm in sorted(first)}
        for a, b in combinations(sorted(first), 2):
            forward = [r[a] / r[b] for r in data if list(r).index(a) < list(r).index(b)]
            reverse = [r[a] / r[b] for r in data if list(r).index(a) > list(r).index(b)]
            pair = dict(forward=median(forward), reverse=median(reverse), median=median(forward + reverse))
            if stage == "confirm":
                pair["ci95"] = interval(forward, reverse)
            out["ratios"][a + b] = pair
    return out


def analyze(doc, *, complete=True):
    require(doc["schema"] == "k2rt.hpc.segments.v1" and doc["cases"], "segment ledger schema")
    catalog = windows()
    require(set(doc["windows"]) <= catalog.keys() and (not complete or set(doc["windows"]) == catalog.keys()), "window inventory")
    require(set(doc["windows"]) == {row["window"] for row in doc["cases"]} and
            len({row["id"] for row in doc["cases"]}) == len(doc["cases"]), "process inventory")
    for window, signature in doc["windows"].items():
        require(set(signature) == {"manifest_sha256", "receipt_sha256", "window_sha256"} and all(map(ishash, signature.values())),
                "window source hashes")
        kind, stage, expected = catalog[window]
        cases = [row for row in doc["cases"] if row["window"] == window]
        require({(row["sample"], row["pd"]) for row in cases} == expected and len(cases) == len(expected), "window case inventory")
        previous = [[0] * 8, [0] * 8]
        for index, row in enumerate(cases, 1):
            require(row["id"] == f"{window}/{index:02}" and row["kind"] == kind and row["stage"] == stage
                    and row["issued_before"] == previous, "window order or physical queue continuity")
            previous = row["issued_after"]
    return [measure(row) for row in doc["cases"]]


def replay(doc):
    try:
        require(canonical(doc) == PUBLISHED, "unregistered segment ledger digest")
        return analyze(doc)
    except (TypeError, IndexError, KeyError, AttributeError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError("malformed segment ledger") from exc


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path)
    args = parser.parse_args()
    print(json.dumps(replay(json.loads(args.ledger.read_bytes())), indent=2, allow_nan=False))
