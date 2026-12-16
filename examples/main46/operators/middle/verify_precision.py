# SPDX-License-Identifier: Apache-2.0
"""Reconcile the ten hardware cases with the model inventory and row sizes."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median


def require(test):
    if not test:
        raise ValueError("unexpected GDN evidence")


def verify():
    root = Path(__file__).resolve().parent
    source = (root / "precision-ledger.json").read_bytes()
    require(hashlib.sha256(source).hexdigest() ==
            "f43e4b2fd037d292fa47f6a4a531ab174038ba7d5e0574d12c5f67716230781e")
    ledger = json.loads(source)
    inventory = json.loads((root.parent / "w5/geometry.json").read_bytes())
    expected = {row["layer"]: (row["input"]["format"], row["output"]["format"])
                for row in inventory["layers"]}
    require(len(expected) == 30)
    seen, exits = set(), set()
    accepted, replayed = 0, 0
    for w in ledger["windows"]:
        require(w["exit_sha256"] not in exits)
        exits.add(w["exit_sha256"])
        require(w["pd1_launches"] == 0 and w["waits"] == 3 * len(w["cases"]))
        rechecked = w["case_status"] == "signed-hold-independent-replay-pass"
        if rechecked:
            require(w["independent_replay_sha256"] ==
                    "245f2e5be16e66b7eb6f66824bc86449565d11184530742763b6fff4727cc096")
            replayed += len(w["cases"])
        else:
            require(w["case_status"] == "signed-pass")
            accepted += len(w["cases"])
        launches = 0
        for case in w["cases"]:
            pair = case["front"], case["out"]
            require(expected[case["layer"]] == pair and pair not in seen)
            seen.add(pair)
            # One control projection and four middle stages, plus both ends.
            costs = {"Q4_K": 2, "Q6_K": 2, "Q5_K": 3, "IQ4_XS": 4}
            launches += 3 * (5 + sum(costs[x] for x in pair))
            steps = case["steps"]
            require([s["step"] for s in steps] == [1, 2, 3])
            for key, n in (("convolution_history", 3*8192),
                           ("recurrent_state", 32*128*128), ("output", 2048)):
                require(case[f"exact_same_contract_{key}_words"] == 3*n)
            for s in steps:
                y = s["output_same_contract"]
                require(s["wait"] == 1 and s["diagnostic_graph_ns"] > 0)
                require(y["different_words"] == 0 and y["words"] == 2048)
                for metric, n in (("output_original", 2048), ("state_original", 524288)):
                    m = s[metric]
                    require(m["words"] == n and math.isfinite(m["rel_l2"]))
            print(case["layer"], *pair, w["case_status"],
                  median(s["diagnostic_graph_ns"] for s in steps)/1e6,
                  max(s["output_original"]["rel_l2"] for s in steps))
        require(launches == w["pd0_launches"])
    require((accepted, replayed) == (7, 3))
    require(seen == set(expected.values()) and len(seen) == ledger["tested_layers"] == 10)
    require(sum(w["full_guard_reads"] for w in ledger["windows"]) == 1470)


if __name__ == "__main__":
    verify()
