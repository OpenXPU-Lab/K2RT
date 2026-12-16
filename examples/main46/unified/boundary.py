# SPDX-License-Identifier: Apache-2.0
"""Recheck published first decode boundary metrics. The private raw tensors stay local."""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORDS = {"next-r": 24576, "next-s": 524288, "y": 2048}


def require(ok, tag):
    if not ok:
        raise ValueError(tag)


def validate(runs, evidence):
    for label, launches in (("m43capb2", 328), ("m43capn10", 298),
                            ("m43caplane", 302), ("m43capcanon", 302)):
        gdn = runs[label]["gdn"]
        require((gdn["rows"], gdn["launches"], gdn["waits"]) == (74, launches * 74, 2220), label)
        report = evidence[label]
        require([r["layer"] for r in report["layers"]] == [i for i in range(40) if i % 4 != 3], label)
        failures = []
        for row in report["layers"]:
            require(set(row["roles_sha256"]) == {"x", "s", "r", *WORDS}, label)
            for role, count in WORDS.items():
                m = row["metrics"][role]
                require(m["words"] == count and 0 <= m["different_words"] <= count, role)
                require(all(math.isfinite(m[k]) and m[k] >= 0 for k in ("max_abs", "rel_l2", "rmse")), role)
                passed = m["rel_l2"] <= 1e-4 and m["max_abs"] <= 3e-4
                require(m["passed"] is passed, role)
                if not passed:
                    failures.append((row["layer"], role))
        expected = [(8, "y"), (17, "y")] if launches in (328, 298) else []
        require(failures == expected and report["passed"] is (not failures), label)
    old = evidence["m43capb2"]["layers"]
    compact = evidence["m43capn10"]["layers"]
    require(all(a["roles_sha256"] == b["roles_sha256"] for a, b in zip(old, compact)), "normal10 equivalence")
    for case in ("zh-1", "en-1"):
        ids = [runs[k]["cases"][case]["sample_sha256"] for k in ("m43capn10", "m43caplane", "m43capcanon")]
        require(ids[1] == ids[2] and (ids[0] == ids[1]) == (case == "en-1"), case)


if __name__ == "__main__":
    validate(*(json.loads((HERE / name).read_bytes()) for name in ("runs.json", "boundaries.json")))
    print("Verified 360 tensor metrics including four expected failures across two controls")
