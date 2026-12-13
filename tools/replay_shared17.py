# SPDX-License-Identifier: Apache-2.0
"""Replay shared-weight full-model observations and optional original tensor archives."""

from argparse import ArgumentParser
import json
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from compiler.portfolio import digest, pin
from examples.kl1_v04.check_logits import capture, compare_output, logits, pinned, rank_rows, require
from examples.kl1_v04.fast16_portfolio import planned_capacity


LEDGER = ROOT / "docs/research/shared17.json"
CONTROL_LEDGER = ROOT / "examples/reuse13/stream16_greedy.json"
CONTROL_LEDGER_SHA256 = "cd99d235d8c0a9e48fea2975c82552b58064fa8f710198e264b726ef09945c36"
LIMIT = .001


def validate(row, fixture):
    return validate_resident(row, fixture, waits=255, transfer=(50846720, 2075648))


def validate_resident(row, fixture, *, waits, transfer):
    mode, blocks = row["mode"], row["weights"]
    requests, calls = row["requests"], row["calls"]
    steps, tokens = len(fixture["call_sha256"]), fixture["prompt_tokens"]
    require(mode in ("natural", "fixed") and len(requests) in (1, 3) and len(calls) == len(requests)*steps
            and row["cpu_operator_fallback"] is False and row["clean_retirement"] is True
            and all(pin(row[k]) for k in ("receipt_sha256", "manifest_sha256", "staged_plan_sha256",
                                         "stdout_sha256", "stack_sha256", "owner_sha256", "native_sha256"))
            and len(row["command_sha256"]) == steps and all(map(pin, row["command_sha256"])),
            "unexpected window or graph identity")
    require(0 < blocks["shared_blocks"] == blocks["resident_blocks"]
            and blocks["blocks_by_step"] == [blocks["resident_blocks"]]*steps
            and 0 < blocks["shared_bytes"] <= blocks["paired_upload_bytes"]
            and blocks["removed_simd_bytes"] > 0 and blocks["eliminated_arena_bytes"] > 0
            and blocks["original_upload_bytes"] + blocks["paired_upload_bytes"] == blocks["observed_upload_bytes"],
            "shared bytes, removed SIMD or transfer accounting changed")
    projections = row["projection_steps"]
    require(len(projections) == steps and all(len(step["replaced"]) == 2 and sum(step["replaced"]) > 0
                and len(step["projected_rows"]) == 2 and sum(step["projected_rows"]) >= sum(step["replaced"])
                for step in projections)
            and row["image_sha256"] and all(map(pin, row["image_sha256"].values()))
            and (row["row_policy_sha256"] is None or pin(row["row_policy_sha256"])), "projection and image inventory")
    for index, request in enumerate(requests):
        group = calls[index*steps:(index+1)*steps]
        ready = request["ready_ns"]
        require(request["prompt_tokens"] == tokens and request["decode_tokens"] == steps-1
                and request["generated_tokens"] == steps and len(ready) == steps
                and pin(request["generated_sha256"]) and (mode == "fixed" or request["generated_sha256"] == fixture["cpu_greedy_sha256"])
                and 0 < ready[0] <= ready[-1] <= request["request_ns"]
                and all(a < b for a, b in zip(ready, ready[1:]))
                and request["prefill_ns"] == group[0]["application_ns"]
                and request["decode_ns"] == sum(call["application_ns"] for call in group[1:])
                and request["prefill_ns"] + request["decode_ns"] <= request["request_ns"], "resident request timing")
    counts = [0, 0]
    accepted, equal = 0, 0
    compared = []
    for index, call in enumerate(calls):
        repeat, step = divmod(index, steps)
        ref = call["fp64"]
        control = call["control_logits_sha256"]
        require((call["repeat"], call["step"]) == (repeat, step)
                and call["capture"] == f"model-{repeat:02d}-{step:02d}.npz"
                and pin(call["npz_sha256"]) and pin(call["logits_sha256"])
                and ref["archive_sha256"] == fixture["call_sha256"][step] and pin(ref["logits_suffix_sha256"])
                and type(ref["top1"]) is bool and type(ref["ordered_top5"]) is bool
                and all(isfinite(ref[k]) and ref[k] >= 0 for k in ("l2", "norm_l2", "rel_l2", "max_abs"))
                and ref["norm_l2"] > 0 and isclose(ref["rel_l2"], ref["l2"]/ref["norm_l2"], rel_tol=1e-13)
                and (control is None or pin(control)) and call["f32_bitwise_vs_baseline"] is
                (None if control is None else call["logits_sha256"] == control), "original vocabulary or numerical evidence")
        ok = ref["top1"] and ref["rel_l2"] <= LIMIT
        require(call["accepted"] is ok and (mode == "fixed" or ok), "independent FP64 gate")
        accepted += ok
        equal += call["f32_bitwise_vs_baseline"] is True
        metrics = call["control_metrics"]
        require((metrics is None) == (control is None), "comparison metric scope")
        if metrics is not None:
            require(all(isfinite(metrics[key]) and metrics[key] >= 0 for key in ("l2", "norm_l2", "rel_l2"))
                    and metrics["norm_l2"] > 0 and isclose(metrics["l2"]/metrics["norm_l2"], metrics["rel_l2"], rel_tol=1e-13)
                    and type(metrics["changed_f32_words"]) is int and 0 <= metrics["changed_f32_words"] <= 130560
                    and (metrics["changed_f32_words"] == 0) is call["f32_bitwise_vs_baseline"]
                    and type(metrics["top1"]) is bool and type(metrics["ordered_top5"]) is bool,
                    "control numerical comparison")
            compared.append(metrics)
        launched = call["dispatch"]
        require(0 < call["submit_wait_ns"] <= call["application_ns"]
                and len(launched) == 2 and all(type(n) is int and n >= 0 for n in launched)
                and launched == row["projection_steps"][step]["physical_launches"], "physical launch or per-call clock")
        execution = call["execution"]
        require(execution["launches"] == sum(launched) and execution["waits"] == waits
                and execution["copy_bytes"] == execution["d2h_bytes"] == execution["h2d_bytes"]
                == transfer[int(step != 0)]
                and all(type(execution[key]) is int and execution[key] > 0
                        for key in ("launch_ns", "wait_ns", "download_ns", "upload_ns")),
                "unexpected dispatch, synchronization or staged transfer")
        counts = [a+b for a, b in zip(counts, launched, strict=True)]
    queues = row["queue_deltas"]
    require(len(queues) == 2 and all(len(q) == 8 and all(type(n) is int and n >= 0 for n in q) for q in queues)
            and counts == [sum(q) for q in queues], "per-queue physical task totals")
    samples = row["hbm"]
    require(len(samples) > 1 and samples[0][0] == 0 and all(len(s) == 3 and min(s) >= 0 for s in samples)
            and all(a[0] < b[0] for a, b in zip(samples, samples[1:])), "invalid relative HBM samples")
    return dict(id=row["id"], mode=mode, requests=len(requests), validated_rows=accepted,
                materialized_rows=len(calls), identical_control_rows=equal if row["baseline_receipt_sha256"] else None,
                control_worst_relative_l2=max((item["rel_l2"] for item in compared), default=None),
                different_control_words=sum(item["changed_f32_words"] for item in compared) if compared else None,
                fp64_worst_rel_l2=max(call["fp64"]["rel_l2"] for call in calls),
                ordered_top5=sum(call["fp64"]["ordered_top5"] for call in calls),
                hbm_peak_bytes=max(a+b for _, a, b in samples),
                hbm_peak_by_pd=[max(s[pd+1] for s in samples) for pd in (0, 1)],
                hbm_planned_by_pd=planned_capacity(row["allocations"], row["page_bytes"]),
                upload_bytes=blocks["observed_upload_bytes"], task_count=counts,
                request_median_ns=median(r["request_ns"] for r in requests),
                prefill_median_ns=median(r["prefill_ns"] for r in requests),
                decode_median_ns=median(r["decode_ns"] for r in requests))


def raw_check(row, fixture, reference, output):
    manifest = json.loads(pinned(reference / "run.json", fixture["reference_sha256"]))
    require(digest(manifest["prompt"]) == fixture["prompt_sha256"] and manifest["backend"] == "direct_float64_oracle"
            and digest(manifest["greedy"]) == fixture["cpu_greedy_sha256"]
            and manifest["weights_sha256"] == fixture["weights_sha256"], "raw reference manifest or input")
    fp64 = []
    for index, pin_ in enumerate(fixture["call_sha256"]):
        name = f"call-{index:02d}.npz"
        require(name == manifest["calls"][index]["archive"], "raw original reference leaf")
        rows, raw, values = logits(pinned(reference / name, pin_), "d", last_rows=1)
        ranks = rank_rows(values)
        require(ranks[0][0] == manifest["calls"][index]["next_token"], "raw original FP64 rank")
        fp64.append(dict(rows=rows, raw=raw, values=values, ranks=ranks, norm=sqrt(fsum(v*v for v in values)),
                         archive_sha256=pin_))
    captures = {}
    for item in row["calls"]:
        measured = capture(output / item["capture"])
        captures[item["repeat"], item["step"]] = measured
        recreated = compare_output(measured, measured, fp64[item["step"]])
        require(item["npz_sha256"] == measured["archive_sha256"] and item["logits_sha256"] == recreated["logits_sha256"]
                and item["fp64"] == recreated["fp64"], "original NPZ or recomputed Float64 metrics differ")
    return captures


def raw_control_check(row, candidate, control):
    for item in row["calls"]:
        key = item["repeat"], item["step"]
        left = candidate[key]
        right = control.get(key, control[0, key[1]])
        changed = sum(left["bits"][i:i+4] != right["bits"][i:i+4] for i in range(0, len(left["bits"]), 4))
        measured = item["control_metrics"]
        norm = sqrt(fsum(y*y for y in right["values"]))
        l2 = sqrt(fsum((a-b)**2 for a, b in zip(left["values"], right["values"], strict=True)))
        require(measured["changed_f32_words"] == changed and measured["norm_l2"] == norm and measured["l2"] == l2
                and measured["top1"] == (left["ranks"][0][0] == right["ranks"][0][0])
                and measured["ordered_top5"] == (left["ranks"] == right["ranks"]), "raw control metrics disagree")


def check_control_links(rows, baseline):
    from hashlib import sha256

    raw = CONTROL_LEDGER.read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == CONTROL_LEDGER_SHA256, "published Stream16 control ledger differs")
    original = json.loads(raw)
    require(original["arms"]["reuse"]["receipt_sha256"] == baseline["receipt_sha256"], "original Stream16 receipt")
    controls = {baseline["receipt_sha256"]: original["comparisons"]}
    controls.update((row["receipt_sha256"], row["calls"]) for row in rows.values())
    for row in rows.values():
        control = row["baseline_receipt_sha256"]
        fingerprints = {(call["repeat"], call["step"]): call["logits_sha256"] for call in controls[control]} if control else {}
        for call in row["calls"]:
            expected = fingerprints.get((call["repeat"], call["step"]), fingerprints.get((0, call["step"])))
            require(call["control_logits_sha256"] == expected, "control logits binding")


def replay(data, raw_sets=()):
    require(data["schema"] == "k2rt.shared17.full-model.v1" and data["fp64_limit"] == LIMIT and data["vocab"] == 130560,
            "shared-weight report schema")
    fixtures = data["fixtures"]
    require(set(fixtures) == {"primary", "alternate"}
            and fixtures["primary"]["weights_sha256"] == fixtures["alternate"]["weights_sha256"]
            and fixtures["primary"]["prompt_sha256"] != fixtures["alternate"]["prompt_sha256"], "CPU input or checkpoint")
    require(all(record["prompt_tokens"] == 28 and len(record["call_sha256"]) == calls
                and all(map(pin, (record["prompt_sha256"], record["weights_sha256"], record["reference_sha256"],
                                  record["cpu_greedy_sha256"],
                                  *record["call_sha256"])))
                for record, calls in zip((fixtures["primary"], fixtures["alternate"]), (6, 4), strict=True)),
            "CPU references and request scope")
    rows = {row["id"]: row for row in data["windows"]}
    require(len(rows) == len(data["windows"]) and "ordered-a-pilot" in rows and "stream-paired-fixed" in rows,
            "window inventory")
    baseline = data["baseline"]
    ns, samples = baseline["request_samples_ns"], baseline["hbm"]
    require(len(ns) == 3 and min(ns) > 0 and median(ns) == baseline["request_median_ns"]
            and baseline["resident_projection_copies"] == 2 and baseline["observed_upload_bytes"] > 0
            and pin(baseline["receipt_sha256"]) and pin(baseline["stack_sha256"])
            and all(row["stack_sha256"] == baseline["stack_sha256"] for row in rows.values())
            and len(samples) > 1 and samples[0][0] == 0 and all(len(s) == 3 and min(s) >= 0 for s in samples)
            and all(a[0] < b[0] for a, b in zip(samples, samples[1:])), "original control scope or resource samples")
    check_control_links(rows, baseline)
    summaries = [validate(row, fixtures[row["fixture"]]) for row in rows.values()]
    failure = data["failed_natural"]
    diagnostic = rows["stream-paired-fixed"]
    require(failure["exit_status"] != 0 and failure["closed"] and pin(failure["receipt_sha256"])
            and failure["capture_sha256"] == diagnostic["calls"][0]["npz_sha256"]
            and failure["first_failed_step"] == 0 and diagnostic["mode"] == "fixed"
            and isclose(failure["rel_l2"], diagnostic["calls"][0]["fp64"]["rel_l2"], rel_tol=1e-13)
            and failure["rel_l2"] > LIMIT,
            "natural failure and independent fixed capture disagree")
    checked = {}
    for label, reference, outputs in raw_sets:
        row = rows[label]
        require(row["receipt_sha256"] not in checked, "duplicate raw window")
        checked[row["receipt_sha256"]] = raw_check(row, fixtures[row["fixture"]], Path(reference), Path(outputs))
    for label, _, _ in raw_sets:
        row = rows[label]
        control = checked.get(row["baseline_receipt_sha256"])
        if control is not None:
            raw_control_check(row, checked[row["receipt_sha256"]], control)
    return dict(windows=summaries, original_tensor_sets=len(raw_sets), failed_natural_verified_by_capture=True,
                control=dict(request_median_ns=median(ns), upload_bytes=baseline["observed_upload_bytes"],
                             hbm_peak_bytes=max(a+b for _, a, b in samples)))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--ledger", type=Path, default=LEDGER)
    cli.add_argument("--raw", action="append", nargs=3, default=[], metavar=("WINDOW", "FP64_DIR", "NPZ_DIR"))
    args = cli.parse_args()
    try:
        result = replay(json.loads(args.ledger.read_bytes()), args.raw)
    except (KeyError, ValueError, OSError) as error:
        cli.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
