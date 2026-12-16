# SPDX-License-Identifier: Apache-2.0
"""Recompute full-input 512-token runs, including divergent continuations."""
import hashlib
import json
from pathlib import Path


def require(ok, field):
    if not ok:
        raise ValueError(field)


def analyze(run):
    record = run["fixed512"]
    case = run["cases"]["ladder/ctx512-cold"]
    require(case["prompt_tokens"] == case["computed_prompt_tokens"] == 512 and
            case["sampled_tokens"] == 8 and case["tpot_intervals"] == 7, "request")
    sample = record["sample"]
    blob = json.dumps(sample, separators=(",", ":")).encode()
    require(len(sample) == 8 and hashlib.sha256(blob).hexdigest() == case["sample_sha256"], "sampling")
    ns = record["ns"]
    layers = sorted(int(i) for i in run["by_layer"])
    require(record["rows"] == [2] + [32]*15 + [28, 4] + [1]*7, "batch boundaries")
    require(len(layers) == 30 and len(ns) == 750 and all(type(n) is int and n > 0 for n in ns), "timeline")
    hits = record["cache"]
    require(hits == sorted(set(hits)) and all(30 <= i < len(ns) for i in hits), "cache indices")
    gdn = run["gdn"]
    require(gdn["saved"] == 2195456 * len(hits), "state traffic")
    for index, layer in enumerate(layers):
        detail = run["by_layer"][str(layer)]
        require(sum(ns[index::30]) == detail["wall_ns"], "per-layer wall time")
        require(2195456 * sum(i % 30 == index for i in hits) == detail["rx"] - detail["tx"], "cache")
    require(sum(ns) == gdn["wall_ns"], "aggregate")
    return {
        "prefill_seconds": sum(ns[30:540]) / 1e9,
        "lane_layers_seconds": sum(ns[i] for i in range(30, 540) if layers[i % 30] in (8, 17)) / 1e9,
        "decode_seconds": sum(ns[540:]) / 1e9,
        "prefill_state_hits": sum(i < 540 for i in hits),
        "decode_state_hits": sum(i >= 540 for i in hits),
        "strict": record["strict"],
    }


def main():
    data = json.loads(Path(__file__).with_name("runs.json").read_bytes())
    control = data["m43q512o1"]["fixed512"]
    token, batch = (data["m43q512lp" + mode] for mode in ("token", "batch"))
    for key in ("hot_d2h", "submissions", "waits", "panels512"):
        require(token[key] == batch[key], key)
    t, b = token["fixed512"], batch["fixed512"]
    require(t["sample"] == b["sample"], "cache generation")
    require(t["cache"] == list(range(540, 750)) and b["cache"] == list(range(60, 750)),
            "token and batch state equality hits")
    require(token["hot_h2d"] - batch["hot_h2d"] == 480 * 2195456, "batch traffic")
    for name, run in data.items():
        if "fixed512" not in run:
            continue
        current = run["fixed512"]
        require(current["request"] == control["request"], "different prompt or parameters")
        first = next((i+1 for i, (a,b) in enumerate(zip(control["sample"], current["sample"])) if a != b), None)
        stats = analyze(run)
        if name == "m43q512l1":
            require(first == 6 and run["gdn"]["launches"] == 521*302, "lane result")
        print(name, json.dumps(dict(stats, first_difference=first)))


if __name__ == "__main__":
    main()
