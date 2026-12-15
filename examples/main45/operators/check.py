"""Recompute hot medians from exported device-window wall times. No card access."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from statistics import median

root = Path(__file__).resolve().parent
raw = json.loads((root / "windows.json").read_bytes())
assert __debug__, "validation requires assertions"
for family in ("iq4",):
    for filename, digest in json.loads((root / family / "manifest.json").read_bytes()).items():
        assert hashlib.sha256((root / family / filename).read_bytes()).hexdigest() == digest
assert len(raw) == 11
for name, rec in raw.items():
    assert rec["launches"][1] == 0 and rec["launches"][0] >= rec["waits"] > 0
    assert rec["hold"] is (name == "iq45")
    for h in [rec["receipt"], rec["exit"], rec["report"], *sum(rec["images"].values(), [])]:
        assert re.fullmatch("[0-9a-f]{64}", h)
dense = [v for k, v in raw.items() if k.startswith("dense")]
assert sum(v["launches"][0] for v in dense) == 2422
assert sum(v["waits"] for v in dense) == 938
samples = defaultdict(list)
for window in ("dense08", "dense09", "dense10", "dense11", "iq45p"):
    for role, order, *times in raw[window]["hot_ns"]:
        assert order in ("ABBA", "BAAB") and len(times) == 4 and min(times) > 0
        group = role.split("-")[0]
        if window == "dense08":
            group = "qkvz"
        if window == "dense11":
            group = "q4" if role in ("out-l02", "out-l34", "out-l38") else "q6"
        for i in (0, 2):
            samples[window, group].append([times[j] for j in sorted((i, i+1), key=order.__getitem__)])
assert sum(len(v) for (window, _), v in samples.items() if window.startswith("dense")) == 720
assert len(samples) == 11
for label, pairs in sorted(samples.items()):
    a, b = zip(*pairs)
    print(*label, len(a), median(a), median(b), sum(x > y for x, y in pairs))
m = raw["moe46"]
assert len(m["a"]) == len(m["b"]) == 6
assert [median(m[k]) for k in "ab"] == [8864489, 8425791.5]
assert all(x > y for x, y in zip(m["a"], m["b"]))
for op, med in (("gu", [320736.5, 339489.5]), ("down", [145870, 190480.5])):
    groups = [[ns for name, ns in raw["moe48"]["hot_ns"] if name == op + "_" + k] for k in "ab"]
    assert all(len(g) == 6 for g in groups) and list(map(median, groups)) == med
