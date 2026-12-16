# SPDX-License-Identifier: Apache-2.0
"""Reconcile mainline model counters without running the model."""
import json
from pathlib import Path
from math import isclose

def require(value):
    if not value:
        raise ValueError("MAIN46 evidence invariant")

def verify(data):
    a, b = data["main45"], data["main46"]
    require(a["cases"].keys() == b["cases"].keys())
    for arm in (a, b):
        def total(k):
            return sum(entry[k] for entry in arm["cases"].values())
        for rate, n, d in (("decode", "tpot_intervals", "decode_ms"),
                           ("prefill", "computed_prompt_tokens", "prefill_ms"),
                           ("request", "sampled_tokens", "wall_ms")):
            require(isclose(arm["rates"][rate], 1000 * total(n) / total(d)))
    for name, old in a["cases"].items():
        for field in ("sampled_tokens", "ids_sha256", "computed_prompt_tokens"):
            require(old[field] == b["cases"][name][field])
    rows = sum(b["rows"])
    heads = b["heads"]
    batches = b["batches"]
    groups = sum(x["groups"] for x in b["grouped"].values())
    require(groups == b["m4"] and groups > 0)
    require(sum(x["rows"] for x in b["grouped"].values()) + b["single"] == rows)
    require(a["submissions"] == 36 * rows + 4 * heads)
    require(a["waits"] == 4 * rows + 2 * heads)
    require(b["submissions"] == a["submissions"] - 8 * groups)
    require(b["waits"] == 4 * (b["single"] + batches) + 2 * heads)
    require(a["hot_d2h"] == b["hot_d2h"] == rows * 60736 + heads * 993280)
    extra = b["hot_h2d"] - rows * 8256 - heads * 16384
    require(a["hot_h2d"] == b["hot_h2d"] and extra >= 0 and extra % 16384 == 0)

if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("model.json").read_bytes())
    verify(data)
    verify(json.loads(Path(__file__).with_name("warm.json").read_bytes()))
    data["main46"]["m4"] += 1
    try:
        verify(data)
    except ValueError:
        print("MAIN46 model ledger and corruption check passed")
    else:
        raise RuntimeError("unexpected acceptance")
