#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Recompute KV scope, trace and output checks on the exported observations."""
from collections import Counter
from pathlib import Path
import math
from functools import lru_cache

from .contracts import MODELS
from .integrity import digest as check_digest, document, require as need

HERE = Path(__file__).resolve().parent
PIN = "b95cec6348d9c0f182f64827257e271d89e4e24f04c9d0540ca294bcd2b513dd"
NAMES = {"m":"minicpm", "t":"tinyllama", "l":"llama2"}
CASES = {
    "continuous-independent-context": ("fresh-short", "initial-continuous"),
    "rollback-identical-replay": ("fresh-short", "replay-identical"),
    "rollback-after-different-tail": ("fresh-short", "replay-after-poison"),
    "metadata-clear-short-to-long": ("fresh-long", "metadata-clear-long"),
    "data-clear-long-to-short": ("fresh-short", "data-clear-short"),
    "independent-long-between-greedy": ("fresh-long", "long-between-greedy"),
    "continuous-greedy-reentry": ("greedy-a", "greedy-b"),
}
ROLLBACK = ("rollback-identical-replay", "rollback-after-different-tail")

def digest(value):
    check_digest(value)
    return value


@lru_cache(maxsize=1)
def _fixture():
    return document(HERE/"kv-regression.json", PIN)


def read(name):
    return _fixture()[name]


def gate():
    # Import the runtime only on explicit replay.
    from runtime.dense_q4.group56.kv57.public import gate as coverage
    return coverage


def components(doc):
    scans = read("scan.jsonl")
    calls = read("flash.jsonl")
    need(len(doc["admission"]) == len(scans) == 14 and len(doc["inspection"]) == 6, "incomplete")
    for i, row in enumerate(doc["admission"]):
        need(row["physical"] == [2, 0, 0], "scan dispatch")
        gate().component(i, row["result"], scans, row["physical"])
    totals = [0, 0]
    for i, case in enumerate(doc["inspection"]):
        q = calls[i]
        need(case["index"] == i and len(case["arms"]) == 4, "four-arm scope")
        need(case["explicit_on"] == 7 and case["xdnn_findmax_off"] == 2, "launch plan")
        need(case["y_words"] * 4 == q["y"] and 0 < case["changed_words"] <= case["y_words"]
             and case["off_dirty_changed"] is True, "ineffective poison")
        clean = digest(case["clean_sha256"])
        for j, a in enumerate(case["arms"]):
            on, dirty = divmod(j, 2)
            k, v = (1107296256, 1115684864) if j == 1 else (q["active_k"], q["active_v"])
            need(a["physical"] == [7, 0, 0], "physical launches")
            need(a["result"] == dict(index=i, k=k, v=v, calls=1, on=on, dirty=dirty), "peak mismatch")
            need((digest(a["y"]) == clean) == (j != 1), "wrong poison response")
        totals[0] += case["changed_words"]
        totals[1] += case["y_words"]
    return totals


def arm(tag, doc, tail):
    name, vocab, steps = NAMES[tag], MODELS[tag][4], 4 if tag == "l" else 6
    reference = read("reference")[name]
    need(doc["rows"] == reference["archive_logit_rows"], "row count")
    need(type(doc["launches"]) is int and doc["launches"] > 0, "empty device")
    need(list(CASES) == [p["case"] for p in doc["pairs"]], "case order")
    digest(doc["logits"])
    need(set(doc["positions"]) == set(ROLLBACK), "positions")
    traces = doc["trace_sha"]
    need(set(traces) == {t for pair in CASES.values() for t in pair}, "trace names")
    for case in doc["pairs"]:
        key = case["case"]
        lhs, rhs = CASES[key]
        # A rollback does not emit the prefill slot. Its reference is fresh-short[1:].
        left = digest(tail) if key in ROLLBACK else digest(traces[lhs])
        exact = left == digest(traces[rhs])
        n = steps + int(key not in ROLLBACK)
        need(n == case["compared_rows"] and case["bitwise"] is exact, "shape or hash")
        need(0 <= case["changed_f32_words"] <= n * vocab and 0 <= case["top1_matches"] <= n,
             "counts")
        need((case["changed_f32_words"] == 0) == exact and 0 <= case["max_abs"] < math.inf, "error")
        if exact:
            need(case["top1_matches"] == n and case["max_abs"] == 0, "false match")
        if key not in ROLLBACK:
            need(exact, "non-rollback regression")
            continue
        seq = doc["positions"][key]
        need([r["pos"] for r in seq] == list(range(17, 17 + steps)), "position indices")
        need(exact == all(r["exact"] for r in seq) and sum(r["top1"] for r in seq) == case["top1_matches"],
             "per-position mismatch")
        need(case["max_abs"] == max(r["max_abs"] for r in seq), "absolute error")
        for r in seq:
            need(type(r["top1"]) is type(r["exact"]) is bool, "position flags")
            need(all(math.isfinite(r[k]) for k in ("max_abs", "kl", "reverse_kl")), "nonfinite error")
            if r["exact"]:
                need(r["top1"] and r["max_abs"] == r["kl"] == r["reverse_kl"] == 0, "position error")
    need(doc["strict"] is all(p["bitwise"] for p in doc["pairs"]), "strict")
    return reference["cases"]


def trace(cases, fixed):
    names = {"data-clear-short", "initial-continuous", "replay-identical", "replay-after-poison"}
    keys = {(l, p, a) for l in (0, 1) for p in (17, 18) for a in names}
    need(len(cases) == 16, "trace count")
    changed = []
    for r in cases:
        ident = (r["layer"], r["position"], r["arm"])
        need(ident in keys and r["mask_changed"] is False, "trace or mask")
        keys.remove(ident)
        if fixed:
            need(r["fa_q_changed_words"] == r["fa_y_changed_words"] == 0, "unrestored attention")
        for which in ("k", "v"):
            a = r[which]
            if fixed:
                need(not a["source_words"] and not a["visible_words"], "visible drift")
            left, right = a["reference"], a["test"]
            for side in (left, right):
                need(side["slot"] == r["position"] and not side["source_to_store_words"]
                     and not side["store_to_fa_words"], "KV write or view mismatch")
                need(0 <= side["physical_peak"] == max(side["live_peak"], side["masked_peak"]) <= 65504,
                     "physical range")
            hidden_change = not a["visible_words"] and left["physical_peak"] != right["physical_peak"]
            need(a["masked_only_peak_change"] is hidden_change, "masked-only attribution")
            if hidden_change:
                need(left["live_peak"] == right["live_peak"] and a["masked_words"] > 0, "unexplained")
                if r["fa_y_changed_words"] and not r["fa_q_changed_words"]:
                    changed.append([*ident, which])
    return changed


def graph(tag, doc, tail):
    name, model, steps = NAMES[tag], MODELS[tag][1], 4 if tag == "l" else 6
    need(doc["model"] == model and doc["deploy"] is False, "model or privilege")
    digest(doc["input_sha"])
    need(doc["library"] == "c640789395b0a3066b0fe27ae55ad21b24a132c71c345d5d3e02ef17440eca25",
         "unrecognized scale library")
    layers = MODELS[tag][6]
    # Context splitting comes from the public, fixed append schedule.
    expected = Counter((len(b)*layers, sum(b)*layers, b.count(1)*layers) for b in gate().basic(layers))
    obs = doc["kv"]["contexts"]
    need(Counter((c, r, t) for c, r, h, t in obs) == expected and all(0 <= h <= c for c, _, h, _ in obs),
         "incomplete query coverage")
    calls, rows, half, _ = map(sum, zip(*obs))
    need(doc["kv"]["coverage"] == dict(calls=calls, mask_rows=rows, half=half,
                                       explicit_scale_launches=calls * 2), "scale dispatches")
    ablate, actual = doc["ablation"], doc["device"]
    need(set(ablate) == set(doc["counts"]) == {"full", "k", "v", "both"}
         and set(actual) == {"0", "1"}, "ablation axes")
    for mode, x in ablate.items():
        reference = arm(tag, x, tail)
        if mode == "full":
            need(not x["strict"], "missing failure")
            for record in x["pairs"]:
                key = record["case"]
                need(set(record) == {"case", "compared_rows", "changed_f32_words", "top1_matches",
                                     "bitwise", "max_abs"}, "pair")
                need(all(record[k] == reference[key][k] for k in record if k != "case"), "baseline changed")
                if key in ROLLBACK:
                    bounds = reference[key]["position_bounds"]
                    need([(r["position"], r["top1_equal"]) for r in bounds] ==
                         [(r["pos"], r["top1"]) for r in x["positions"][key]], "ranking changed")
        for trace_name, h in ablate["full"]["trace_sha"].items():
            if not trace_name.startswith("replay-"):
                need(x["trace_sha"][trace_name] == h, "unrelated output changed")
        cnt = doc["counts"][mode]
        need(cnt["calls"] == cnt["mask_copies"] == calls and cnt["queries"] == rows, "scope count")
        need(sum(cnt[k] for k in ("alias", "empty", "hole", "ineligible", "layout", "mask", "scope")) == 0,
             "ineligible invocation")
        need(cnt["rows"] == cnt["visible"] + cnt["hidden"] and 0 < cnt["visible"] < cnt["rows"], "coverage")
        for axis in ("k", "v"):
            restricted = mode in (axis, "both")
            need(cnt[axis] == (cnt["visible"] if restricted else cnt["rows"])
                 and cnt[axis + "_trim"] == (calls if restricted else 0), "wrong intervention")
    for key, mode in [("0", "full"), ("1", "both")]:
        d = actual[key]
        need(d["strict"] is (key == "1"), "qualification")
        need(all(v == d[k] for k, v in ablate[mode].items() if k != "launches"), "scope not reproduced")
    need(actual["1"]["launches"] - actual["0"]["launches"] == doc["kv"]["launch_delta"], "dispatch delta")
    hints = trace(doc["before"], False)
    trace(doc["after"], True)
    sensitivity = Counter()
    for case in ROLLBACK:
        for i in range(steps):
            sensitivity[tuple(mode for mode in ("full", "k", "v", "both")
                              if ablate[mode]["positions"][case][i]["exact"])] += 1
    return name, calls, rows, hints, dict(sensitivity)


def run():
    print("poison (unfixed / words)", components(read("components.json")))
    tails = read("aligned.json")
    need(set(tails) == set(MODELS), "missing model")
    for tag in NAMES:
        print(graph(tag, read(f"rollback-{tag}.json"), tails[tag]))


if __name__ == "__main__":
    run()
