# SPDX-License-Identifier: Apache-2.0
"""Recompute retrieval criteria independently of the performance comparisons."""
from pathlib import Path
import json
import runpy

root = Path(__file__).resolve().parent
quality = runpy.run_path(str(root / "client.py"))["quality"]


def check(ok):
    if not ok:
        raise ValueError("inconsistent retrieval evidence")


def verify(name, row):
    item = json.loads((root / "fixtures" / (name + ".json")).read_bytes())
    answers = item["goal"]["answer_words"]
    checks = quality(row["answer"], answers)
    check(all(row[k] == value for k, value in checks.items()))
    check(row["cache_gate"] and row["cached_tokens"] == row["timings"]["cache_n"] == 0)
    check(row["timings"]["prompt_n"] == row["prompt_tokens"])
    check(row["timings"]["predicted_n"] == row["completion_tokens"])
    check(0 < row["completion_tokens"] <= item["request"]["max_tokens"])
    return row["answer"] == " ".join(answers)


data = json.loads((root / "long46.json").read_bytes())
r = data["sse_summary"]
check(not verify("ctx4032-cold", r))
check(r["prompt_tokens"] == 4032 and r["codes_ordered"] and not r["exact"])
g = data["grouped_callbacks"]
check(len(g["layers"]) == 16)
for entry in g["layers"].values():
    check(entry["rows"] == 4032)
    check(entry["waits"] == entry["batches"] * 4)
    check(entry["launches"] == 36 * entry["rows"] - 8 * entry["groups"])
for k, value in g["total"].items():
    check(sum(entry[k] for entry in g["layers"].values()) == value)
print("Grouped expert slots", 4 * g["total"]["groups"], "of", 8 * g["total"]["rows"])

arms = json.loads((root / "format46.json").read_bytes())
check(set(arms) == {"standard", "reverse"})
for order, arm in arms.items():
    check(len(arm) == 4)
    for role in ("cold", "reuse"):
        for style, n in (("original", 128), ("explicit", 144)):
            name = "ctx128-" + role
            row = arm[name + "-" + style]
            check(row["prompt_tokens"] == n)
            check(verify(name, row) == row["byte_exact"])
            print(order, role, style, row["codes_ordered"], row["byte_exact"])
