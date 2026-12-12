#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay the published resident-request arithmetic and evidence checks."""

from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
from statistics import median


DATA = Path(__file__).resolve().parents[1]/"docs/research/scale13.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def replay(data):
    windows = {w["window"]: w for w in data["windows"]}
    require(len(windows) == len(data["windows"]) and data["baseline"] in windows, "duplicate or missing window")
    ref = windows[data["baseline"]]["per_step"]
    stats = {}
    for name, w in windows.items():
        require(not w["cpu_operator_fallback"] and not w["fixed_input"], "unexpected execution path")
        runs, rows = w["generations"], w["per_step"]
        require(len(runs) == w["repeats"] == 3 and len(rows) == 18 and len(w["calls"]) == 6, "trajectory")
        launches = [0, 0]
        for i, row in enumerate(rows):
            r, s = divmod(i, 6)
            require((row["repeat"], row["step"], row["logit_words"]) == (r,s,130560), "logit coverage")
            cpu, base = row["fp64"], row["lm2"]
            require(cpu["archive_sha256"] == ref[i]["fp64"]["archive_sha256"] and cpu["top1"] and
                    0 <= cpu["rel_l2"] <= w["limit"] <= .01 and
                    isclose(cpu["rel_l2"],cpu["l2"]/cpu["norm_l2"],rel_tol=1e-12), "reference gate")
            same = row["logits_sha256"] == ref[i]["logits_sha256"]
            require(base["bitwise"] == same == (base["different_fp32_words"] == 0), "output digest")
            if w["rectangular_contract"] is None:
                require(same and cpu["ordered_top5"], "matched product order")
            c, plan = row["counters"], w["calls"][s]
            require(0 < row["submit_and_wait_ns"] <= row["application_ns"] and
                    c["copy_bytes"] == plan["copy_bytes"] and c["waits"] == plan["waits"] and
                    c["launches"] == plan["launch_count"] == sum(plan["launches"].values()), "counter mismatch")
            for key, count in plan["launches"].items():
                launches[int(key.split(":")[0])] += count
        require(launches == w["physical_tasks"], "physical task inventory")
        for i, run in enumerate(runs):
            seq = rows[i*6:i*6+6]
            require(run["prompt_rows"] == 28 and run["committed_decode_tokens"] == 5 and
                    run["committed_generated_tokens"] == 6 and run["prefill_ns"] == seq[0]["application_ns"]
                    and run["decode_ns"] == sum(r["application_ns"] for r in seq[1:])
                    and run["request_wall_ns"] >= run["prefill_ns"] + run["decode_ns"], "time boundary")
        usage = []
        for step, group in enumerate(w.get("rectangles", [])):
            active = total = operand = fc = 0
            for g in group:
                a = g["rows"]*g["width"]*g["depth"]*g["terms"]*g["count"]
                b = g["m"]*g["n"]*g["k"]*g["calls"]*g["count"]
                c = g["n"]*g["k"]*g["calls"]*g["count"]
                require(0 < a <= b and (a,b,c) == (g["useful_int8_macs"],g["submitted_int8_macs"],
                                                      g["weight_operand_bytes"]), "rectangle accounting")
                active += a
                total += b
                operand += c
                fc += g["calls"]*g["count"]
            require(fc == sum(v for k,v in w["calls"][step]["launches"].items()
                              if k.endswith(":xdnn_i8_products")), "matrix count")
            usage.append(dict(useful_fraction=active/total, fc=fc, operand_bytes=operand))
        stats[name] = dict(schedule=w["schedule"], compact=w["rectangular_contract"], joined=w["joined_rows"],
            prefill_ms=median(g["prefill_ns"] for g in runs)/1e6,
            first_ms=median(g["first_ready_ns"] for g in runs)/1e6,
            decode_tps=median(5e9/g["decode_ns"] for g in runs),
            wall_ms=median(g["request_wall_ns"] for g in runs)/1e6,
            request_tps=median(6e9/g["request_wall_ns"] for g in runs),
            peak_sampled_bytes=w["peak_sampled_hbm_bytes"],
            max_l2=max(r["fp64"]["rel_l2"] for r in rows),
            bitwise=sum(r["lm2"]["bitwise"] for r in rows),
            top5=sum(r["fp64"]["ordered_top5"] for r in rows), usage=usage)
    return stats


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--self-test",action="store_true")
    args = cli.parse_args()
    raw = DATA.read_bytes()
    data = json.loads(raw)
    report = replay(data)
    if args.self_test:
        for key in ("application_ns", "logit_words", "logits_sha256"):
            bad = deepcopy(data)
            bad["windows"][1]["per_step"][0][key] = 0
            try:
                replay(bad)
            except ValueError:
                continue
            raise AssertionError("accepted corrupt " + key)
    print(json.dumps(dict(sha256=sha256(raw).hexdigest(), windows=report),indent=2))
