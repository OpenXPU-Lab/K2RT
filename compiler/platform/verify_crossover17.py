# SPDX-License-Identifier: Apache-2.0
"""Verify the original crossover wave timings, cached payloads and owner retirement."""

from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

from crossover17 import CALIBRATION_WAVES, FAILED_TRANSACTION, HOLDOUT_WAVES, ORDER, bind, calibrate
from routes import digest, require
from verify_workloads17 import audit_stats, raw_rows


def verify(folder):
    key = json.loads((folder/"fixture"/"key.json").read_bytes())
    key["budget"]["pd1"] = {name: list(reversed(value)) if isinstance(value, list) else value
                            for name, value in key["budget"]["pd0"].items()}
    width = math.prod(key["shape"])
    raw = (folder/"calibration"/"arms.json").read_bytes()
    cal, report = json.loads(raw), json.loads((folder/"crossover.json").read_bytes())
    hold = report["holdouts"]
    require(report["schema"] == 1 and report["backend"] == key["backend"]
            and digest(raw) == report["calibration_sha256"] and not set(cal["inputs"]) & set(hold["inputs"])
            and cal["tokens"] == key["fixture"]["ids"] and len(set(hold["tokens"])) == 32
            and not set(cal["tokens"]) & set(hold["tokens"]),
            "resident crossover provenance or independent inputs")
    fresh = calibrate(cal["arms"], sdk=key["backend"]=="sdk")
    diagnostic = report.get("diagnostic_only", False)
    proof = report["calibration_sha256"]
    frozen = fresh
    if diagnostic:
        archive = json.loads((folder/"frozen-policy.json").read_bytes())
        require(archive["failed_transaction"] == FAILED_TRANSACTION
                and archive["calibration_inputs"] == cal["inputs"] and archive["holdout_inputs"] == hold["inputs"]
                and archive["calibration_references"] == cal["references"]
                and archive["holdout_references"] == hold["references"], "diagnostic frozen input identity")
        frozen, proof = archive["policy"], archive["calibration_sha256"]
    require(json.loads(json.dumps(frozen)) == report["policy"]
            and json.loads(json.dumps(fresh)) == report.get("fresh_policy", report["policy"]),
            "resident crossover frozen policy")
    physical = [0, 0]
    checked = {}
    values = 0
    peak_error = 0
    rejections = []

    def audit_arm(arm, waves, expected, cohort, arm_index):
        nonlocal values, peak_error
        pds = [0, 1] if arm["route"] == "replicas" else [0]
        require(arm["domains"] == pds and len(arm["waves"]) == waves and
                arm["begin_ns"] < arm["ready_ns"] < arm["end_ns"] and
                arm["end_ns"]-arm["begin_ns"] == arm["wall_ns"], "resident crossover arm")
        counts = Counter()
        last = arm["ready_ns"]
        def check_value(row, sample, phase, wave=None):
            nonlocal values, peak_error
            pin = row["output"]
            require(re.fullmatch("[0-9a-f]{64}", pin), "resident output identity")
            cache = pin, expected[sample][0]
            if cache not in checked:
                target = expected[sample][1]
                output = raw_rows(folder/"payloads"/f"{pin}.f32", pin, width)
                error = [abs(y-ref) for y, ref in zip(output, target, strict=True)]
                ratios = [d/(1e-4+1e-4*abs(ref)) for d,ref in zip(error,target,strict=True)]
                rejected = [i for i,r in enumerate(ratios) if not math.isfinite(r) or r > 1]
                worst = max(range(width), key=lambda i: ratios[i] if math.isfinite(ratios[i]) else math.inf)
                checked[cache] = (max(error), max(ratios), rejected,
                                  (worst, output[worst], target[worst], error[worst], ratios[worst]))
            error, ratio, failed, worst = checked[cache]
            if failed:
                require(diagnostic and "rejected" in row, "resident crossover FP32")
                rejected = row["rejected"]
                word, observed, target, difference, normalized = worst
                expected_details = {"word":word, "observed":observed, "expected":target,
                                    "absolute_error":difference, "normalized_error":normalized}
                context = dict(route=arm["route"], waves=waves, pd=row["pd"], cohort=cohort,
                               arm=arm_index, phase=phase, row=word//key["shape"][1],
                               column=word%key["shape"][1])
                if wave is not None:
                    context.update(wave=wave, index=row["index"])
                require(rejected["sample"] == sample and rejected["output_sha256"] == pin
                        and rejected["failing_words"] == len(failed)
                        and all(rejected[k] == v for k,v in context.items())
                        and all(math.isclose(rejected[k],v,rel_tol=1e-12) if math.isfinite(v)
                                else isinstance(rejected[k],str) for k,v in expected_details.items()),
                        "resident diagnostic failure detail")
                rejections.append(rejected)
            else:
                require("rejected" not in row and row["max_abs"] == error and
                        math.isclose(row["max_normalized_error"], ratio, rel_tol=1e-12), "resident crossover output error")
            values += width
            if math.isfinite(error):
                peak_error = max(peak_error, error)
        require([row["pd"] for row in arm["warm"]] == pds, "resident warm inventory")
        for warm in arm["warm"]:
            check_value(warm, warm["pd"], "warm")
        for i, wave in enumerate(arm["waves"]):
            rows = wave["requests"]
            require(last <= wave["begin_ns"] < wave["end_ns"] <= arm["end_ns"] and len(rows) == 16,
                    "resident wave clocks")
            last = wave["end_ns"]
            per = Counter(row["pd"] for row in rows)
            require(set(per) == set(pds), "resident wave worker use")
            counts.update(per)
            for j, row in enumerate(rows):
                require(row["index"] == j and row["sample"] == (i+j)%16 and
                        wave["begin_ns"] <= row["begin"] < row["graph_begin"] < row["graph_end"] < row["end"]
                        <= wave["end_ns"], "resident request provenance")
                check_value(row, row["sample"], "timed", i)
            for pd in pds:
                lane = sorted((row for row in rows if row["pd"] == pd), key=lambda row: row["begin"])
                require(all(a["end"] <= b["begin"] for a,b in zip(lane,lane[1:])), "owner stream overlap")
        for j, pd in enumerate(pds):
            loaded = arm["loaded"][j]
            audit_stats(loaded, loaded, key, f"pd{pd}", 0)
            audit_stats(arm["after"][j], loaded, key, f"pd{pd}", counts[pd]+1)
            audit_stats(arm["retired"][j], loaded, key, f"pd{pd}", counts[pd]+1, True)
            physical[pd] += counts[pd]+1
        require(arm["graph_calls_by_pd"] == [counts[pd]+int(pd in pds) for pd in (0, 1)], "resident wave counts")
        return dict(route=arm["route"], full_ns=arm["wall_ns"],
                    warm_median_ns=median(wave["end_ns"]-wave["begin_ns"] for wave in arm["waves"]),
                    counts_by_pd=[counts[pd] for pd in (0, 1)])

    def inputs(name, section):
        audit_folder = folder/name
        require(len(set(section["inputs"])) == len(section["references"]) == 16, "resident crossover inputs")
        outputs = []
        for i, (xpin, pin) in enumerate(zip(section["inputs"], section["references"], strict=True)):
            require(all(map(math.isfinite, raw_rows(audit_folder/f"x{i:02}.f32", xpin, width))), "resident input FP32")
            outputs.append((pin,raw_rows(audit_folder/f"ref{i:02}.f32", pin, width)))
        return outputs

    expected = inputs("calibration", cal)
    for i, arm in enumerate(cal["arms"]):
        audit_arm(arm, CALIBRATION_WAVES, expected, "calibration", i)
    expected = inputs("holdout", hold)
    trials = {}
    for n in HOLDOUT_WAVES:
        rows = hold["horizons"][str(n)]
        cold = bind(key, frozen, n, proof, diagnostic=diagnostic)
        warm = bind(key, frozen, n, proof, resident=True, diagnostic=diagnostic)
        selected = cold["route"]
        other = "replicas" if selected == "pd0" else "pd0"
        require(rows["cold_route"] == selected and rows["warm_route"] == warm["route"]
                and rows["cold_plan"] == json.loads(json.dumps(cold))
                and rows["warm_plan"] == json.loads(json.dumps(warm))
                and [arm["route"] for arm in rows["arms"]] == [selected,other,other,selected], "resident holdout route")
        trials[str(n)] = [audit_arm(arm, n, expected, "holdout", i) for i,arm in enumerate(rows["arms"])]
    require(physical == report["graph_calls_by_pd"], "resident crossover physical census")
    if diagnostic:
        journal = folder/"fp32-failures.jsonl"
        emitted = [json.loads(line) for line in journal.read_bytes().splitlines()] if journal.exists() else []
        canonical = lambda row: json.dumps(row, sort_keys=True)
        require(sorted(map(canonical, emitted)) == sorted(map(canonical, rejections)), "resident rejected output inventory")
    return dict(policy=frozen, holdouts=trials, physical_expected=[13*n for n in physical],
                checked_values=values, max_abs=peak_error, unique_output_comparisons=len(checked),
                diagnostic_only=diagnostic, rejected_outputs=len(rejections), numeric_pass=not rejections)


if __name__ == "__main__":
    result = verify(Path(sys.argv[1]))
    print(json.dumps(result, indent=2))
    if result["diagnostic_only"] or not result["numeric_pass"]:
        raise SystemExit(2)
