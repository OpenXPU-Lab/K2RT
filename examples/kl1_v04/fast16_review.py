# SPDX-License-Identifier: Apache-2.0
"""Recompute full folded-model observations from their published counters."""

import math
import re
import json
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
import sys


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


SHA = re.compile(r"[0-9a-f]{64}")
COUNTERS = ("h2d_bytes", "d2h_bytes", "copy_bytes", "launches", "waits")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(row):
    requests, calls, samples = row["requests"], row["calls"], row["hbm_samples"]
    repeats = len(requests)
    require(repeats in (1, 3) and len(calls) == repeats * 6 and row["prompt_rows"] == 28
            and row["greedy"] is True and row["decode_calls_per_request"] == 5
            and row["independent_fp64_limit"] == 0.001, "complete greedy model evidence")
    for name in ("receipt_sha256", "manifest_sha256", "stdout_sha256", "model_sha256", "reference_sha256",
                 "owner_sha256", "provider_sha256"):
        require(SHA.fullmatch(row[name]), "invalid evidence identity")
    require(len(row["command_sha256"]) == 6 and all(SHA.fullmatch(pin) for pin in row["command_sha256"]),
            "invalid graph identity")
    require(len(samples) > 1 and samples[0][0] == 0 and all(len(s) == 3 and min(s) >= 0 for s in samples)
            and all(a[0] < b[0] for a, b in zip(samples, samples[1:])), "nonmonotonic HBM evidence")
    for i, request in enumerate(requests):
        prefill, *decode = calls[i * 6:(i + 1) * 6]
        require(request["prefill_ns"] == prefill["application_ns"]
                and request["decode_ns"] == sum(step["application_ns"] for step in decode)
                and request["prefill_ns"] + request["decode_ns"] <= request["request_ns"] <= row["process_ns"]
                and 0 < request["first_result_ns"] <= request["request_ns"], "inconsistent timing boundary")
    for call in calls:
        scalar = (call["l2"], call["norm_l2"], call["max_abs"])
        require(SHA.fullmatch(call["array_sha256"]) and SHA.fullmatch(call["f32_sha256"])
                and all(math.isfinite(x) and x >= 0 for x in scalar) and call["norm_l2"] > 0
                and type(call["top1"]) is bool and type(call["ordered_top5"]) is bool
                and call["top1"] and call["l2"] / call["norm_l2"] <= 0.001, "external FP64 gate")
        require(all(call["graph"][k] <= call["counters"][k] for k in COUNTERS)
                and all(call["graph"][k] == call["counters"][k] for k in ("copy_bytes", "launches", "waits"))
                and call["graph"]["h2d_bytes"] == call["graph"]["d2h_bytes"] == call["graph"]["copy_bytes"],
                "submitted graph counters disagree")
        graph, observed, payload = call["graph"], call["counters"], call["unique_payload"]
        padded_tokens = (payload["token_id_bytes"] + 63) // 64 * 64
        require(observed["h2d_bytes"] == graph["h2d_bytes"] + padded_tokens + payload["rotary_coefficient_bytes"]
                and observed["d2h_bytes"] == graph["d2h_bytes"] + payload["materialized_output_bytes"]
                + call["diagnostic_download_bytes"], "directional transfer accounting")
    transfers = {k: sum(c["counters"][k] for c in calls) for k in COUNTERS}
    physical = [sum(lane) for lane in row["per_queue_tasks"]]
    expected_domains = 1 if row["lowering"]["schedule"] == "one" else 2
    require(len(physical) == 2 and sum(n > 0 for n in physical) == expected_domains
            and all(len(lane) == 8 and min(lane) >= 0 for lane in row["per_queue_tasks"])
            and sum(physical) == transfers["launches"] and row["clean_retirement"] is True
            and row["resident_weight_payload_bytes"] > 0, "physical completion and resident payload")
    return dict(
        tag=row["tag"], recipe=row["recipe"], repeats=repeats, greedy_decode_tokens=repeats * 5,
        request_median_ns=median(r["request_ns"] for r in requests),
        decode_tokens_per_second=repeats * 5 * 1e9 / sum(r["decode_ns"] for r in requests),
        peak_hbm_by_pd_bytes=[max(s[i] for s in samples) for i in (1, 2)],
        peak_hbm_bytes=max(a + b for _, a, b in samples),
        resident_weight_payload_bytes=row["resident_weight_payload_bytes"],
        max_fp64_relative_l2=max(c["l2"] / c["norm_l2"] for c in calls),
        fp64_gate_passes=len(calls), fp64_ordered_top5=sum(c["ordered_top5"] for c in calls),
        physical_tasks_by_pd=physical, call_counters=transfers,
    )


def replay(bundle):
    require(bundle["schema"] == "fast16.full-model.v1" and bool(bundle["rows"]), "full-model review schema")
    summary = [validate(row) for row in bundle["rows"]]
    require(summary == bundle["summary"] and len(summary) == len(bundle["comparisons"]), "summary metrics changed")
    controls = [row for row in bundle["rows"] if row["recipe"] == "fold9"]
    require(bool(controls), "missing the folded control")
    baseline = controls[0]
    identity = ("model_sha256", "reference_sha256", "provider_sha256", "owner_sha256", "hardware_stack_sha256")
    for row, comparison in zip(bundle["rows"], bundle["comparisons"], strict=True):
        require((row["tag"], row["case"]) == (comparison["tag"], comparison["case"])
                and all(row[k] == baseline[k] for k in identity), "mismatched model or runtime provenance")
        _check_word_comparison(baseline, row, comparison)
    by_identity = {(row["tag"], row["case"]): row for row in bundle["rows"]}
    require(len(by_identity) == len(summary), "duplicate recorded model arm")
    for comparison in bundle.get("topology", []):
        control = by_identity[comparison["control_tag"], comparison["control_case"]]
        candidate = by_identity[comparison["tag"], comparison["case"]]
        require(control["recipe"] == "head6-dual" and candidate["recipe"] in
                ("head6-dual-siblings", "head6-dual-one")
                and {k: v for k, v in control["lowering"].items() if k != "schedule"} ==
                {k: v for k, v in candidate["lowering"].items() if k != "schedule"},
                "topology comparison changed the numerical lowering")
        _check_word_comparison(control, candidate, comparison)
    if "counterbalanced" in bundle:
        require(bundle["counterbalanced"] == counterbalanced(summary), "paired median comparison changed")
    return summary


def _check_word_comparison(baseline, row, comparison):
    shifts = comparison["different_f32_words"]
    require(len(shifts) == len(row["calls"]) == len(baseline["calls"]), "output comparison extent")
    for n, old, new in zip(shifts, baseline["calls"], row["calls"], strict=True):
        require(type(n) is int and 0 <= n <= 130560 and (n == 0) ==
                (old["f32_sha256"] == new["f32_sha256"]), "FP32 payload comparison contradicts hashes")


def counterbalanced(summary):
    """Summarize the explicit fold, candidate, candidate, fold sequence."""
    if len(summary) < 4:
        return None
    forward, candidate, repeated, reverse = summary[:4]
    if forward["recipe"] != "fold9" or reverse["recipe"] != "fold9" or (
            candidate["recipe"] == "fold9" or repeated["recipe"] != candidate["recipe"]):
        return None
    pairs = []
    for order, control, offered in (("AB", forward, candidate), ("BA", reverse, repeated)):
        pairs.append(dict(
            order=order, control_tag=control["tag"], candidate_tag=offered["tag"],
            request_median_ns=[control["request_median_ns"], offered["request_median_ns"]],
            decode_tokens_per_second=[control["decode_tokens_per_second"], offered["decode_tokens_per_second"]],
            latency_change_fraction=offered["request_median_ns"] / control["request_median_ns"] - 1,
            hbm_saved_bytes=control["peak_hbm_bytes"] - offered["peak_hbm_bytes"],
            resident_weight_saved_bytes=control["resident_weight_payload_bytes"] - offered["resident_weight_payload_bytes"],
        ))
    return dict(recipe=candidate["recipe"], pairs=pairs)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--recorded", type=Path, required=True)
    cli.add_argument("--calibration", type=Path, help="trusted calibration for a separate holdout receipt")
    args = cli.parse_args()
    data = json.loads(args.recorded.read_bytes())
    if data["schema"] == "fast16.holdout.v1":
        from examples.kl1_v04.fast16_portfolio import trusted_calibration, verify_holdout

        if args.calibration is None:
            cli.error("holdout replay requires its --calibration file")
        decision = data["decision"]
        calibration = trusted_calibration(args.calibration, decision["calibration_file_sha256"])
        result = verify_holdout(data["row"], decision, calibration)
        require(result == data["summary"], "holdout summary changed")
    else:
        summary = replay(data)
        result = dict(summary=summary, counterbalanced=counterbalanced(summary))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
