# SPDX-License-Identifier: Apache-2.0
"""Recompute the Block15 ledger, with optional original receipts and FP64 reference."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import re
from statistics import median
from struct import iter_unpack
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.kl1_v04.check_logits import (  # noqa: E402
    CALL_HASHES, REFERENCE, VOCAB, WEIGHTS, capture, compare_output, read_reference,
)


ARMS = {
    "prov15compacta": ("q8-fuse", "q8", "fuse", "greedy"),
    "prov15s4wide": ("s4-widened-fuse", "s4-widened", "fuse", "fixed"),
    "prov15s4dense": ("s4-packed-fuse", "s4-packed", "fuse", "fixed"),
    "prov15tilea": ("q8-tile", "q8", "tile", "greedy"),
    "prov15tileb": ("s4-packed-tile", "s4-packed", "tile", "fixed"),
}
BASE_ARMS = tuple(list(ARMS.values())[:3])
COUNTERS = ("launches", "waits", "h2d_bytes", "d2h_bytes", "copy_bytes")
SCHEMA = "k2rt.block15.v1"
REPEATS, PROMPT, DECODE = 3, 28, 5
LIMIT = .001


def require(test, explanation):
    if not test:
        raise ValueError(explanation)


def digest(data):
    return sha256(data).hexdigest()


def singleton(items, name):
    matches = [item for item in items if item["event"] == name]
    require(len(matches) == 1, f"expected a single {name} event")
    return matches[0]


def counters(row):
    return {key: row[key] for key in COUNTERS}


def queue_deltas(case, device):
    before = case["pre"]["devices"][device]
    after = case["post"]["devices"][device]
    for snapshot in (before, after):
        require(snapshot["state"] == "RUNNING" and snapshot["error"] == "no error"
                and snapshot["hbm_pages"] == 0 and not snapshot["sessions"],
                "physical domain failed the idle health gate")
    require(before["resets"] == after["resets"], "physical domain reset")
    return [b - a for a, b in zip(before["issued_by_queue"], after["issued_by_queue"], strict=True)]


def sample_hbm(case):
    origin = case["samples"][0][0]
    relative = []
    for ns, per_domain in case["samples"]:
        values = []
        for domain, sample in enumerate(per_domain):
            state, error, resets, hbm = sample[:4]
            require(state == "RUNNING" and error == "no error"
                    and resets == case["pre"]["devices"][str(domain)]["resets"]
                    and hbm >= 0, "unhealthy intermediate device sample")
            values.append(hbm)
        relative.append([ns - origin, *values])
    return relative


def compare_gate(log, measured):
    return (log["materialized_rows"] == 1
            and log["logits"]["values"] == VOCAB
            and log["top1_matches"] == int(measured["top1"])
            and log["ordered_top5_matches"] == int(measured["ordered_top5"])
            and isclose(log["logits"]["max_abs"], measured["max_abs"], rel_tol=1e-9)
            and isclose(log["logits"]["rel_l2"], measured["rel_l2"], rel_tol=1e-9))


def read_calls(events, case, directory, ref, fixed):
    call_events = [e for e in events if e["event"] == "call"]
    paths = [f"output/model-{repeat:02d}-{step:02d}.npz"
             for repeat in range(REPEATS) for step in range(DECODE + 1)]
    require(len(call_events) == len(paths) and set(case["tensors"]) == set(paths)
            and {f"output/{p.name}" for p in (directory / "output").glob("model-*.npz")} == set(paths),
            "unexpected signed capture set")
    outputs, bits = [], []
    positions = [(repeat, step) for repeat in range(REPEATS) for step in range(DECODE + 1)]
    for (repeat, step), event, relpath in zip(positions, call_events, paths, strict=True):
        require((event["repeat"], event["step"]) == (repeat, step)
                and event["phase"] == ("prefill" if step == 0 else "decode")
                and event["committed_history"] == PROMPT + step
                and event["committed_output_tokens"] == step + 1, "call sequence changed")
        actual = capture(directory / relpath)
        require(case["tensors"][relpath] == actual["archive_sha256"]
                and actual["ranks"][0][0] == event["selected_token"], "readback integrity changed")
        fp64 = compare_output(actual, actual, ref[step])["fp64"]
        accepted = fp64["top1"] and fp64["rel_l2"] <= LIMIT
        require(compare_gate(event["comparison"], fp64) and event["passed"] == accepted,
                "runner and independent FP64 comparison disagree")
        require(fixed or accepted, "greedy Q8 missed the FP64 gate")
        outputs.append(dict(
            npz_sha256=actual["archive_sha256"], f32_sha256=digest(actual["bits"]),
            fp64={k: fp64[k] for k in ("l2", "norm_l2", "max_abs", "top1", "ordered_top5")},
            application_ns=event["application_ns"], submit_wait_ns=event["submit_and_wait_ns"],
            counters=counters(event["counters"]), diagnostic_d2h_bytes=event["diagnostic_download_bytes"],
            graph=counters(event["execute_counters"]), unique_payload=event["unique_payload"],
        ))
        bits.append(actual["bits"])
    return outputs, bits, call_events


def read_requests(events, calls, fixed, ref):
    mode = "fixed_trajectory" if fixed else "generation"
    requests = [e for e in events if e["event"] in ("fixed_trajectory", "generation")]
    require(len(requests) == REPEATS, "incomplete request set")
    time_fields = ("prefill_ns", "decode_ns", "request_wall_ns", "validation_session_wall_ns")
    results = []
    for repeat, request in enumerate(requests):
        batch = calls[repeat * (DECODE + 1):(repeat + 1) * (DECODE + 1)]
        start = request["request_start_ns"]
        ready_ns = [x["token_ready_ns"] - start for x in batch]
        require(request["event"] == mode and request["repeat"] == repeat and request["mode"] == "tail_wait"
                and request["prompt_rows"] == PROMPT and request["committed_decode_tokens"] == DECODE
                and request["committed_generated_tokens"] == DECODE + 1
                and request["request_end_ns"] - start == request["request_wall_ns"]
                and request["first_token_ready_ns"] == batch[0]["token_ready_ns"]
                and request["last_token_ready_ns"] == batch[-1]["token_ready_ns"]
                and request["generated_ids"] == [x["selected_token"] for x in batch],
                "request clock or output sequence contract")
        gates = [e for e in events if e["event"] == "external_comparison_required" and e["repeat"] == repeat]
        if fixed:
            require([(e["step"], e["q8_gate"]) for e in gates] == [(e["step"], e["passed"]) for e in batch],
                    "fixed trajectory did not preserve its external gate results")
        else:
            require(not gates and request["generated_ids"] == [ref[s]["ranks"][0][0] for s in range(DECODE + 1)],
                    "committed Q8 tokens changed from the FP64 greedy sequence")
        results.append({**{k: request[k] for k in time_fields}, "ready_ns": ready_ns})
    return results


def read_arm(evidence, tag, ref):
    arm, precision, fanout, mode = ARMS[tag]
    files = evidence / "evidence" / tag
    receipt_raw = (files / "receipt.json").read_bytes()
    manifest_raw = (files / "manifest.json").read_bytes()
    receipt, manifest = json.loads(receipt_raw), json.loads(manifest_raw)
    (case,) = receipt["cases"]
    require(receipt["passed"] and case["passed"] and case["rc"] == 0 and receipt["clock"] == "monotonic_ns"
            and case["request"]["xdnn_only"] and manifest["requests"] == [case["request"]],
            "failed device window or staged identity drift")
    require(receipt["sample_fields"][:4] == ["state", "error", "resets", "hbm_bytes"],
            "unknown device sampling format")
    require(digest(case["stdout"].encode()) == case["stdout_sha256"]
            and digest(case["stderr"].encode()) == case["stderr_sha256"], "recorded log hash mismatch")
    events = [json.loads(line) for line in case["stdout"].splitlines() if line.startswith("{")]
    plan = singleton(events, "prepared")
    uploaded = singleton(events, "weights_uploaded")
    fixed = mode == "fixed"
    completed = singleton(events, "s4_capture_complete" if fixed else "workload_pass")["provider"]
    close = singleton(events, "close")
    require(plan["stage"] == "model" and plan["profile"] == "single-last"
            and plan["fanout"] == fanout and plan["repetitions"] == REPEATS and plan["fixed_input"] == fixed
            and plan["weights_sha256"] == WEIGHTS and plan["reference_sha256"] == REFERENCE
            and not plan["cpu_operator_fallback"] and not plan["coordinated_data_parallel"]
            and plan["inter_domain_route"] == "explicit_host_staging", "model or route contract changed")
    require(close["status"] == 0 and close["before"] == completed
            and not close["external_recovery_required"] and not close["retained"]
            and not any(completed[k] for k in ("failed", "pending_mask", "ambiguous_mask"))
            and completed["pd_mask"] == 3
            and completed["launches"] == completed["launch_attempts"], "owner was not retired cleanly")
    guards = [e["guards"] for e in events if e["event"] == "guards"]
    require(len(guards) == 2 and guards[0] and guards[0] == guards[1], "arena guard changed")
    relative = sample_hbm(case)
    queue = [queue_deltas(case, device) for device in ("0", "1")]
    require([sum(row) for row in queue] == case["delta"] == case["request"]["expected"], "queue mismatch")
    retired_s, retired = case["retirement"][-1]
    require(all(not sessions and pages == 0 and state == "RUNNING" for sessions, pages, state in retired),
            "device retirement sample shows remaining state")
    pins = manifest["sha256"]
    plan_path = f"plans/{case['request']['id']}.json"
    signed_names = (plan_path, "src/examples/kl1_v04/run.py", "src/compiler/v04/block15.py",
                    "owner/libk2rt.so", "lib/libk2rt-v04-native.so", "reference/run.json",
                    *(f"reference/call-{step:02d}.npz" for step in range(DECODE + 1)))
    require(all(receipt["files"][name] == pins[name] for name in signed_names if name in pins)
            and pins["reference/run.json"] == REFERENCE
            and [pins[f"reference/call-{s:02d}.npz"] for s in range(DECODE + 1)] == list(CALL_HASHES),
            "staged manifest and original graph/reference disagree")
    calls, bits, logs = read_calls(events, case, evidence / "readback" / tag / case["request"]["id"], ref, fixed)
    expected_contract = {"q8": "original", "s4-widened": "s4-k32-fp16-factor-f32-ordered-widened",
                         "s4-packed": "s4-k32-fp16-factor-f32-ordered-packed"}
    require(plan["numerical_contract"] == expected_contract[precision]
            and plan["weight_payload_bytes"] == uploaded["counters"]["h2d_bytes"], "weight upload contract")
    for step, expected in enumerate(plan["calls"]):
        require(all(calls[index]["graph"]["copy_bytes"] == expected["copy_bytes"]
                    and calls[index]["graph"]["launches"] == expected["launch_count"]
                    and calls[index]["graph"]["waits"] == expected["waits"]
                    for index in range(step, len(calls), DECODE + 1)), "graph counter drift")
    row = dict(
        arm=arm, source_tag=tag, precision=precision, fanout=fanout, mode=mode,
        receipt_sha256=digest(receipt_raw), manifest_sha256=digest(manifest_raw),
        stdout_sha256=case["stdout_sha256"], stderr_sha256=case["stderr_sha256"],
        plan_manifest_sha256=pins[plan_path], commands_sha256=plan["submitted_command_sha256"],
        runner_sha256=pins["src/examples/kl1_v04/run.py"], codec_sha256=pins.get("src/compiler/v04/block15.py"),
        owner_sha256=pins["owner/libk2rt.so"], native_sha256=receipt["files"]["lib/libk2rt-v04-native.so"],
        images=[dict(pd=e["pd"], sha256=e["sha256"]) for e in plan["images"]],
        weight_layout=plan["weight_layout"], weight_bytes=plan["weight_payload_bytes"],
        panel_weight_bytes=plan["panel_weight_bytes"], weight_upload_ns=uploaded["counters"]["upload_ns"],
        process_ns=round(case["wall_process_s"] * 1e9), retirement_ns=round(retired_s * 1e9),
        peak_host_rss_bytes=singleton(events, "process_stats")["peak_rss_bytes"],
        finals=counters(completed), post_weight=counters(uploaded["provider"]),
        code_bytes=[completed["code_h2d_bytes"], completed["code_d2h_bytes"]],
        physical_queues=queue, hbm_samples=relative, requests=read_requests(events, logs, fixed, ref), calls=calls,
    )
    return row, bits


def pairs(rows):
    return [(a, b) for a in rows for b in rows if a["fanout"] == "fuse"
            and (a["precision"] == "s4-widened" and b["arm"] == "s4-packed-fuse"
                 or a["precision"] == b["precision"] and b["fanout"] == "tile")]


def collect(evidence, ref_folder, tags):
    ref = read_reference(ref_folder)
    rows, raw = [], {}
    for tag in tags:
        row, raw[tag] = read_arm(evidence, tag, ref)
        rows.append(row)
    comparisons = []
    for a, b in pairs(rows):
        left, right = raw[a["source_tag"]], raw[b["source_tag"]]
        changes = [0 if x == y else sum(i != j for i, j in zip(iter_unpack("<I", x), iter_unpack("<I", y),
                                                                     strict=True))
                   for x, y in zip(left, right, strict=True)]
        comparisons.append(dict(control=a["arm"], candidate=b["arm"], differing_f32_words=changes))
    return dict(schema=SCHEMA, weights_sha256=WEIGHTS, fp64_reference_sha256=REFERENCE,
                fp64_call_sha256=list(CALL_HASHES), fp64_logits_suffix_sha256=[digest(r["raw"]) for r in ref.values()],
                repeats=REPEATS, prompt_rows=PROMPT, decode_calls=DECODE, vocabulary=VOCAB, fp64_rel_l2_limit=LIMIT,
                arms=rows, comparisons=comparisons)


def sha_field(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def calculate(row):
    arm, precision, fanout, mode = ARMS[row["source_tag"]]
    require((row["arm"], row["precision"], row["fanout"], row["mode"]) == (arm, precision, fanout, mode),
            "recorded arm identity")
    require(all(sha_field(row[k]) for k in ("receipt_sha256", "manifest_sha256", "stdout_sha256",
                                          "stderr_sha256", "plan_manifest_sha256", "runner_sha256",
                                          "owner_sha256", "native_sha256"))
            and (sha_field(row["codec_sha256"]) or precision == "q8" and row["codec_sha256"] is None)
            and len(row["commands_sha256"]) == DECODE + 1 and all(map(sha_field, row["commands_sha256"]))
            and {image["pd"] for image in row["images"]} == {0, 1}
            and all(sha_field(image["sha256"]) for image in row["images"]), "recorded asset identities")
    samples = row["hbm_samples"]
    require(samples[0][0] == 0 and all(len(s) == 3 and min(s) >= 0 for s in samples)
            and all(a[0] < b[0] for a, b in zip(samples, samples[1:])), "relative HBM samples")
    calls = row["calls"]
    requests = row["requests"]
    queues = row["physical_queues"]
    require(len(calls) == REPEATS * (DECODE + 1) and len(requests) == REPEATS
            and len(queues) == 2 and all(len(q) == 8 and min(q) >= 0 and sum(q) > 0 for q in queues),
            "recorded workload extent")
    spans, ttfts, decode_spans, agreements, l2_errors, max_abs, totals = [], [], [], [], [], [], {}
    for repeat, request in enumerate(requests):
        group = calls[repeat * (DECODE + 1):(repeat + 1) * (DECODE + 1)]
        steps = [c["application_ns"] for c in group]
        marks = request["ready_ns"]
        wall = request["request_wall_ns"]
        require(len(marks) == DECODE + 1 and 0 < marks[0] <= steps[0]
                + max(0, wall - sum(steps))
                and all(b - a >= interval for a, b, interval in zip(marks, marks[1:], steps[1:]))
                and marks[-1] <= wall <= request["validation_session_wall_ns"]
                and request["prefill_ns"] == steps[0] and request["decode_ns"] == sum(steps[1:])
                and sum(steps) <= wall <= row["process_ns"], "recorded request timing")
        spans.append(wall)
        ttfts.append(marks[0])
        decode_spans.append(request["decode_ns"])
    for index, call in enumerate(calls):
        step = index % (DECODE + 1)
        fp64 = call["fp64"]
        require(sha_field(call["npz_sha256"]) and sha_field(call["f32_sha256"])
                and all(isfinite(fp64[k]) and fp64[k] >= 0 for k in ("l2", "max_abs", "norm_l2"))
                and fp64["norm_l2"] > 0 and type(fp64["top1"]) is bool and type(fp64["ordered_top5"]) is bool
                and (not fp64["ordered_top5"] or fp64["top1"])
                and 0 <= call["submit_wait_ns"] <= call["application_ns"], "recorded full logit data")
        l2_errors.append(fp64["l2"] / fp64["norm_l2"])
        max_abs.append(fp64["max_abs"])
        agreements.append(fp64["top1"])
        chunk = call["counters"]
        graph = call["graph"]
        payload = call["unique_payload"]
        aligned_tokens = (payload["token_id_bytes"] + 63) // 64 * 64
        require(all(0 <= graph[k] <= chunk[k] for k in COUNTERS)
                and chunk["launches"] == graph["launches"] > 0 and chunk["waits"] == graph["waits"] > 0
                and chunk["copy_bytes"] == graph["copy_bytes"]
                and graph["h2d_bytes"] == graph["d2h_bytes"] == graph["copy_bytes"]
                and payload["materialized_output_bytes"] == VOCAB * 4
                and payload["token_id_bytes"] == 4 * (PROMPT if step == 0 else 1)
                and chunk["d2h_bytes"] == graph["d2h_bytes"] + payload["materialized_output_bytes"]
                + call["diagnostic_d2h_bytes"]
                and chunk["h2d_bytes"] == graph["h2d_bytes"] + aligned_tokens
                + payload["rotary_coefficient_bytes"], "per-call transfer reconciliation")
        for key in COUNTERS:
            totals[key] = totals.get(key, 0) + chunk[key]
    finals, post_weight = row["finals"], row["post_weight"]
    require(all(finals[k] >= post_weight[k] + totals[k] for k in COUNTERS)
            and all(finals[k] == totals[k] + post_weight[k] for k in ("launches", "waits", "copy_bytes"))
            and finals["launches"] == sum(map(sum, queues))
            and post_weight["h2d_bytes"] >= row["weight_bytes"] >= row["panel_weight_bytes"] > 0
            and row["code_bytes"][0] == row["code_bytes"][1] > 0, "whole-process counter reconciliation")
    gate_passes = sum(r <= LIMIT and agrees for r, agrees in zip(l2_errors, agreements, strict=True))
    require(gate_passes == (len(calls) if mode == "greedy" else 0), "published FP64 outcome changed")
    return dict(
        fp64_passes=gate_passes, fp64_top1=sum(agreements), fp64_ordered_top5=sum(
            call["fp64"]["ordered_top5"] for call in calls),
        fp64_max_rel_l2=max(l2_errors), fp64_max_abs=max(max_abs),
        peak_hbm_by_pd_bytes=[max(s[i] for s in samples) for i in (1, 2)],
        peak_simultaneous_hbm_bytes=max(a + b for _, a, b in samples),
        hbm_samples=len(samples), request_median_ns=median(spans), ttft_median_ns=median(ttfts),
        decode_median_ns=median(decode_spans), completed_decode_calls_per_second=REPEATS * DECODE * 1e9 / sum(decode_spans),
        returned_argmax_per_request_second=REPEATS * (DECODE + 1) * 1e9 / sum(spans),
        physical_tasks_by_pd=list(map(sum, queues)), weight_bytes=row["weight_bytes"],
        warm_three_requests=totals, process_transfer_counters=finals, process_ns=row["process_ns"],
        retirement_ns=row["retirement_ns"],
    )


def replay(ledger):
    require(ledger["schema"] == SCHEMA and ledger["weights_sha256"] == WEIGHTS
            and ledger["fp64_reference_sha256"] == REFERENCE and ledger["fp64_call_sha256"] == list(CALL_HASHES)
            and len(ledger["fp64_logits_suffix_sha256"]) == DECODE + 1
            and all(map(sha_field, ledger["fp64_logits_suffix_sha256"]))
            and (ledger["repeats"], ledger["prompt_rows"], ledger["decode_calls"], ledger["vocabulary"],
                 ledger["fp64_rel_l2_limit"]) == (REPEATS, PROMPT, DECODE, VOCAB, LIMIT), "Block15 cohort contract")
    arms = ledger["arms"]
    summary = {row["arm"]: calculate(row) for row in arms}
    require(len(summary) == len(arms) and {arm[0] for arm in BASE_ARMS} <= summary.keys(), "incomplete cohort")
    expected_pairs = pairs(arms)
    require(len(expected_pairs) == len(ledger["comparisons"]), "incomplete pair comparisons")
    savings = []
    for (a, b), comparison in zip(expected_pairs, ledger["comparisons"], strict=True):
        aa, bb = a["arm"], b["arm"]
        differences = comparison["differing_f32_words"]
        require((comparison["control"], comparison["candidate"]) == (aa, bb)
                and len(differences) == len(a["calls"]), "incorrect pair association")
        require(a["owner_sha256"] == b["owner_sha256"] and a["native_sha256"] == b["native_sha256"],
                "paired owner or provider identity mismatch")
        if a["precision"] == b["precision"]:
            require(a["images"] == b["images"] and a["weight_layout"] == b["weight_layout"]
                    and a["weight_bytes"] == b["weight_bytes"], "placement comparison changed weights or images")
        else:
            require(a["codec_sha256"] == b["codec_sha256"] and a["runner_sha256"] == b["runner_sha256"],
                    "packing comparison changed the host conversion")
        for n, x, y in zip(differences, a["calls"], b["calls"], strict=True):
            require(type(n) is int and 0 <= n <= VOCAB and (n == 0) == (x["f32_sha256"] == y["f32_sha256"]),
                    "F32 word comparison disagrees with payload digest")
            require(n != 0 or x["fp64"] == y["fp64"], "identical payloads disagree on the external gate")
        require(not any(differences), "layout comparison failed the exact FP32 gate")
        before, after = summary[aa], summary[bb]
        savings.append(dict(
            control=aa, candidate=bb, bitwise_equal_arrays=differences.count(0),
            compared_arrays=len(differences), compared_f32_words=len(differences) * VOCAB,
            differing_f32_words=sum(differences),
            weight_bytes_saved=before["weight_bytes"] - after["weight_bytes"],
            sampled_hbm_bytes_saved=(before["peak_simultaneous_hbm_bytes"] - after["peak_simultaneous_hbm_bytes"]),
            request_median_ns_change=after["request_median_ns"] - before["request_median_ns"],
            warm_host_staged_bytes_saved_per_direction=(
                before["warm_three_requests"]["copy_bytes"] - after["warm_three_requests"]["copy_bytes"]),
        ))
    return dict(arms=summary, pairs=savings)


def write_ledger(path, ledger):
    # Preserve every HBM sample with one line per sample to keep the ledger diffable.
    text = json.dumps(ledger, indent=2, ensure_ascii=True, allow_nan=False)
    text = re.sub(r"(?m)^        \[\n          (\d+),\n          (\d+),\n          (\d+)\n        \]",
                  r"        [\1, \2, \3]", text)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--ledger", type=Path, default=ROOT / "docs/research/block15.json")
    cli.add_argument("--evidence", type=Path, help="authorized root containing evidence/ and readback/")
    cli.add_argument("--reference", type=Path, help="authorized pinned float64 reference directory")
    cli.add_argument("--collect", nargs="+", choices=ARMS, help="replace the ledger with these source tags")
    args = cli.parse_args()
    if bool(args.evidence) != bool(args.reference) or (args.collect and not args.evidence):
        cli.error("raw replay and collection require both --evidence and --reference")
    if args.collect:
        ledger = collect(args.evidence, args.reference, args.collect)
        result = replay(ledger)
        write_ledger(args.ledger, ledger)
        level = "original-verified and projected"
    else:
        ledger = json.loads(args.ledger.read_bytes())
        result = replay(ledger)
        level = "recorded recomputation"
        if args.evidence:
            tags = [row["source_tag"] for row in ledger["arms"]]
            require(collect(args.evidence, args.reference, tags) == ledger,
                    "published ledger disagrees with original observations")
            level = "original-verified"
    print(json.dumps(dict(verification=level, **result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
