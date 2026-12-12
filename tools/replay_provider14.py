# SPDX-License-Identifier: Apache-2.0
"""Recalculate graph comparisons and per-domain kernel selection from the public receipt."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from compiler.v04.mac14_policy import decide


def require(test, message):
    if not test:
        raise ValueError(message)


def replay(data, profile):
    require(sha256(profile).hexdigest() == data["calibration_sha256"], "calibration identity")
    choice = decide(json.loads(profile), data["pins"])
    required = {(pd, n, 2048) for pd in (0, 1) for n in (6144, 7680, 18432, 97920)}
    require(set(choice) == required and all(v == "dual" for v in choice.values()), "per-domain issue selection")
    trials = data["crossover"]
    joint = data["combination"]
    require(len(trials) == 8 and len(joint) == 4, "incomplete graph comparison")
    if trials:
        order = ("xdnn", "dual", "fold", "slices", "slices", "fold", "dual", "xdnn")
        require([row["run"] for row in trials] == [f"phase-{i}-{k}" for i,k in enumerate(order)], "crossover order")
        require(len({row["native_library"] for row in trials}) == 1, "different providers in crossover")
        for i in range(4):
            a, b = trials[i], trials[7-i]
            require(a["command_sha"] == b["command_sha"] and a["product_launches"] == b["product_launches"],
                    "graph changed on reverse run")
        require(trials[1]["copy_bytes"] - trials[3]["copy_bytes"] == 261120, "sharded output payload")
    order = ("fold", "combo", "combo", "fold")
    require([row["run"] for row in joint] == [f"joint-{i}-{k}" for i, k in enumerate(order)], "joint order")
    require(joint[0]["command_sha"] == joint[3]["command_sha"] == trials[2]["command_sha"]
            and joint[1]["command_sha"] == joint[2]["command_sha"], "joint graph identity")
    require(joint[0]["copy_bytes"] - joint[1]["copy_bytes"] == 261120, "joint copy reduction")
    for i, row in enumerate(trials + joint):
        control = trials[0]
        require(all(row[k] == control[k] for k in ("native_library", "pd", "launch", "wait", "budget_bytes")),
                "provider, allocation or task counts changed")
        require(row["pd"] == [20808, 6156] and row["launch"] == 1484 and row["wait"] == 255,
                "unexpected replay counters")
        require(row["copy_bytes"] == (2588672 if i in (3, 4, 9, 10) else 2849792), "bridge accounting")
        transport = row["decode_bytes"]
        require(transport["copy_bytes"] == row["copy_bytes"]
                and transport["h2d_bytes"] == row["copy_bytes"] + 576
                and transport["d2h_bytes"] == row["copy_bytes"] + 587264
                and transport["code_d2h_bytes"] == transport["code_h2d_bytes"] == 0, "resident transfer")
        require(all(m >= n > 0 for m, n in zip(row["sampled_hbm_bytes"], row["budget_bytes"], strict=True))
                and row["process_s"] * 1e9 > sum(ns[-1] for ns in row["timing_ns"]), "resource scope")
        expected = (256, 84, 0, 84, 84, 0, 84, 256, 0, 0, 0, 0)[i]
        routes = row["product_launches"]
        require(sum(routes.values()) == 256 and sum(n for key, n in routes.items() if "xdnn" in key) == expected,
                "product substitution count")
        require(sum(x["weight_operand_bytes"] for x in row["inventory"]) == 6747586560,
                "operand count changed")
    arms = data["arms"] + trials + joint
    reference = arms[0]
    for arm in arms:
        for key in ("weights", "plan", "reference", "contract", "selected_tokens", "useful_macs"):
            require(arm[key] == reference[key], key)
        require(arm["logits_sha256"] == reference["logits_sha256"] and len(arm["logits_sha256"]) == 18,
                "output hash mismatch")
        require(len(arm["command_sha"]) == 6 and sum(arm["pd"]) ==
                3 * (arm["prefill_launches"] + arm["launch"] * 5), "launch accounting")
        useful = issued = instances = 0
        for panel in arm["inventory"]:
            u = panel["rows"] * panel["width"] * panel["depth"] * panel["terms"] * panel["count"]
            s = panel["m"] * panel["n"] * panel["k"] * panel["calls"] * panel["count"]
            require(0 < u <= s and u == panel["useful_int8_macs"] and s == panel["submitted_int8_macs"],
                    "product geometry")
            require(panel["weight_operand_bytes"] == panel["n"] * panel["k"] * panel["calls"] * panel["count"],
                    "logical operand bytes")
            useful += u
            issued += s
            instances += panel["count"]
        require((useful, issued) == (arm["useful_macs"], arm["nominal_macs"]) and
                useful / issued == arm["ratio"], "product total")
        require(instances == sum(arm["product_launches"].values()), "product routes")
        times = arm["timing_ns"]
        require(len(times) == 3 and all(0 < a+b <= wall and b > 0 for a,b,wall in times), "clock scope")
        first, dec, wall = map(median, zip(*times))
        require(first / 1e6 == arm["median_prefill_ms"] and 5e9 / dec == arm["median_decode_tps"]
                and wall / 1e6 == arm["median_request_ms"], "timings")
        require(arm["top5_matches_fp64"] == 18 and arm["max_rel_l2_fp64"] < .001, "FP64 comparison")
        if arm["ratio"] == 1:
            require(not any("xdnn" in k for k in arm["product_launches"]), "folded product routes")
        print(f'{arm["run"]}  prefill {first/1e6:.3f} ms  decode {5e9/dec:.3f} tok/s  '
              f'wall {wall/1e6:.3f} ms  useful {100*useful/issued:.3f}%')

    for window in (trials, joint):
        for i in range(len(window) // 2):
            a, b = window[i], window[-1-i]
            first, dec, wall = map(median, zip(*(a["timing_ns"] + b["timing_ns"])))
            print(f'{a["run"]} + {b["run"]}  prefill {first/1e6:.3f} ms  '
                  f'decode {5e9/dec:.3f} tok/s  wall {wall/1e6:.3f} ms')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "docs/research")
    args = parser.parse_args()
    replay(json.loads((args.root / "provider14.json").read_bytes()), (args.root / "mac14-profile.json").read_bytes())


if __name__ == "__main__":
    main()
