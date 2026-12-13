# SPDX-License-Identifier: Apache-2.0
"""Recompute the paired SDNN model study against the Q8 fuse ledger."""

from argparse import ArgumentParser
from base64 import b64decode
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median
from struct import iter_unpack
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_block15 import (
    CALL_HASHES, COUNTERS, DECODE, LIMIT, PROMPT, REFERENCE, ROOT, VOCAB, WEIGHTS,
    calculate, capture, compare_gate, compare_output, counters, digest, queue_deltas,
    read_arm, read_reference, require, sample_hbm, sha_field, singleton, write_ledger,
)
from compiler.v04.paired_images15 import IMAGES


SCHEMA = "k2rt.paired15.v1"
CONTROL = ROOT / "docs/research/block15.json"
ORIGINAL = "prov15compacta"
PRODUCT = "k2rt_block8"
SIMD_DECODE = "k2rt_perf_q8_interleaved_decode"
SIMD_PREFILL = "k2rt_perf_q8_interleaved_prefill"
SYMBOLS = {symbol: (engine, pin) for symbol, engine, pin in IMAGES.values()}
QUEUE = re.compile(rb"\s*tq([0-7])\s*:\s*[A-Z]+\s*/\s*\d+\s*/\s*\d+\s*/\s*(\d+)(?:\s*/\s*\d+){3}\s*")
TAG = re.compile(r"prov15pair[a-z0-9]+")


def queue_receipt(case):
    raw_hashes = []
    for k in ("pre", "post"):
        snapshot = case[k]
        require(len(snapshot["tqinfo_b64"]) == 2 and not snapshot["compute_holders"], "device queue or owner inventory")
        hashes = []
        for pd, encoded in enumerate(snapshot["tqinfo_b64"]):
            point = snapshot["devices"][str(pd)]
            raw = b64decode(encoded, validate=True)
            found = [m.groups() for line in raw.splitlines() if (m := QUEUE.fullmatch(line))]
            require(len(found) == 8 and sorted(int(i) for i, _ in found) == list(range(8))
                    and [int(x) for _, x in sorted(found)] == point["issued_by_queue"]
                    and digest(raw) == point["tqinfo_sha256"], "driver queue text differs from the receipt")
            hashes.append(digest(raw))
        raw_hashes.append(hashes)
    require(case["pre"]["services"] == case["post"]["services"]
            and case["pre"]["boot_id"] == case["post"]["boot_id"], "host or service identity changed")
    values = [queue_deltas(case, str(pd)) for pd in (0, 1)]
    require([sum(row) for row in values] == case["delta"] == case["request"]["expected"], "physical queue totals")
    return values, raw_hashes


def split_symbols(command_counts):
    result = [{}, {}]
    for name, n in command_counts.items():
        pd, sep, symbol = name.partition(":")
        require(pd in ("0", "1") and sep and re.fullmatch(r"k2rt_[a-z0-9_]+", symbol)
                and type(n) is int and n > 0, "invalid projection dispatch count")
        result[int(pd)][symbol] = n
    return result


def collect_call(index, event, case, directory, reference, control):
    repeat, step = divmod(index, DECODE + 1)
    name = f"output/model-{repeat:02d}-{step:02d}.npz"
    require((event["repeat"], event["step"]) == (repeat, step)
            and event["phase"] == ("decode" if step else "prefill")
            and event["committed_history"] == PROMPT + step
            and event["committed_output_tokens"] == step + 1, "full-model call sequence changed")
    actual = capture(directory / name)
    require(case["tensors"][name] == actual["archive_sha256"]
            and actual["ranks"][0][0] == event["selected_token"], "signed full-logit capture changed")
    measured = compare_output(actual, actual, reference[step])["fp64"]
    require(compare_gate(event["comparison"], measured)
            and event["passed"] == (measured["top1"] and measured["rel_l2"] <= LIMIT), "FP64 reference gate changed")
    bits = actual["bits"]
    original = control[index]
    mismatch = 0 if bits == original else sum(
        a != b for a, b in zip(iter_unpack("<I", bits), iter_unpack("<I", original), strict=True))
    return dict(
        npz_sha256=actual["archive_sha256"], f32_sha256=digest(bits),
        different_from_q8_f32_words=mismatch,
        fp64={k: measured[k] for k in ("l2", "norm_l2", "max_abs", "top1", "ordered_top5")},
        application_ns=event["application_ns"], submit_wait_ns=event["submit_and_wait_ns"],
        diagnostic_download_bytes=event["diagnostic_download_bytes"], counters=counters(event["counters"]),
        graph=counters(event["execute_counters"]), unique_payload=event["unique_payload"],
    )


def collect_requests(events, call_events, ref, fixed):
    expected = "fixed_trajectory" if fixed else "generation"
    requests = [e for e in events if e["event"] in ("fixed_trajectory", "generation")]
    require(len(requests) * (DECODE + 1) == len(call_events), "incomplete request set")
    results = []
    for repeat, event in enumerate(requests):
        start = event["request_start_ns"]
        group = call_events[repeat * (DECODE + 1):(repeat + 1) * (DECODE + 1)]
        marks = [call["token_ready_ns"] for call in group]
        selected = [call["selected_token"] for call in group]
        require(event["event"] == expected and event["repeat"] == repeat and event["mode"] == "tail_wait"
                and event["prompt_rows"] == PROMPT and event["committed_decode_tokens"] == DECODE
                and event["committed_generated_tokens"] == DECODE + 1 and event["generated_ids"] == selected
                and event["request_end_ns"] - start == event["request_wall_ns"]
                and event["first_token_ready_ns"] == marks[0] and event["last_token_ready_ns"] == marks[-1],
                "request mode, timestamps or selected IDs changed")
        gates = [(e["step"], e["q8_gate"]) for e in events
                 if e["event"] == "external_comparison_required" and e["repeat"] == repeat]
        if fixed:
            require(gates == [(c["step"], c["passed"]) for c in group], "fixed trajectory gate transcript")
        else:
            require(not gates and all(c["passed"] for c in group)
                    and selected == [ref[s]["ranks"][0][0] for s in range(DECODE + 1)], "greedy FP64 gate")
        results.append(dict(
            prefill_ns=event["prefill_ns"], decode_ns=event["decode_ns"], request_wall_ns=event["request_wall_ns"],
            validation_session_wall_ns=event["validation_session_wall_ns"], ready_ns=[ns - start for ns in marks],
        ))
    return results


def collect_candidate(evidence, tag, reference, baseline_bits):
    require(TAG.fullmatch(tag), "incorrect evidence tag")
    folder = evidence / "evidence" / tag
    raw, manifest_raw = [(folder / name).read_bytes() for name in ("receipt.json", "manifest.json")]
    receipt, manifest = json.loads(raw), json.loads(manifest_raw)
    (case,) = receipt["cases"]
    require(receipt["passed"] and case["passed"] and case["rc"] == 0 and receipt["clock"] == "monotonic_ns"
            and receipt["sample_fields"][:4] == ["state", "error", "resets", "hbm_bytes"]
            and manifest["requests"] == [case["request"]] and case["request"]["mixed"]
            and not case["request"]["xdnn_only"], "not a successful paired mixed-engine window")
    argv = case["request"]["argv"]
    require(argv.count("--paired-images") == 1 and "--fanout=fuse" in argv
            and digest(case["stdout"].encode()) == case["stdout_sha256"]
            and digest(case["stderr"].encode()) == case["stderr_sha256"], "staged route or log digest")
    events = [json.loads(line) for line in case["stdout"].splitlines() if line.startswith("{")]
    plan = singleton(events, "prepared")
    fixed, repeats = plan["fixed_input"], plan["repetitions"]
    require(fixed == ("--fixed-input" in argv) and repeats == (1 if fixed else 3)
            and plan["stage"] == "model" and plan["profile"] == "single-last" and plan["fanout"] == "fuse"
            and plan["weights_sha256"] == WEIGHTS and plan["reference_sha256"] == REFERENCE and plan["resident_images"]
            and not plan["cpu_operator_fallback"] and not plan["coordinated_data_parallel"]
            and plan["inter_domain_route"] == "explicit_host_staging", "paired full-model contract changed")
    plans = plan["paired"]
    sources = ("src/examples/kl1_v04/run.py", "src/compiler/v04/paired_graph15.py",
               "src/compiler/v04/paired_tiles15.py", "src/compiler/v04/paired_images15.py")
    plan_name = f"plans/{case['request']['id']}.json"
    require(manifest["sha256"]["reference/run.json"] == REFERENCE, "staged reference identity")
    for name in (*sources, plan_name, "owner/libk2rt.so", "reference/run.json",
                 *(f"reference/call-{step:02d}.npz" for step in range(DECODE + 1))):
        require(manifest["sha256"][name] == receipt["files"][name], "staged source differs from receipt")
    require([manifest["sha256"][f"reference/call-{s:02d}.npz"] for s in range(DECODE + 1)] == list(CALL_HASHES),
            "staged reference files differ from oracle")
    for name, (_, _, pin) in IMAGES.items():
        image = f"assets/deep15/{name}.bin"
        require(manifest["sha256"][image] == receipt["files"][image] == pin, "staged paired image pin")
    binds = [(e["pd"], e["symbol"]) for e in events if e["event"] == "bind_begin"]
    bind_count = singleton(events, "images_bound")["counters"]
    require(len(binds) == len(set(binds)) == bind_count["bindings"]
            and set(binds) == {(e["pd"], e["symbol"]) for e in plan["images"]}
            and bind_count["code_h2d_bytes"] == bind_count["code_d2h_bytes"] > 0
            and singleton(events, "physical_launch_views_validated")["replay"], "physical image binding inventory")
    image_rows = []
    for image in plan["images"]:
        symbol = image["symbol"]
        engine = plan["resident_engines"][symbol]
        require((engine, image["sha256"]) == SYMBOLS.get(symbol, ("cl", image["sha256"])), "resolved execution image")
        image_rows.append(dict(pd=image["pd"], symbol=symbol, engine=engine, sha256=image["sha256"]))
    before = singleton(events, "weights_uploaded")
    final = singleton(events, "paired_capture_complete" if fixed else "workload_pass")["provider"]
    close = singleton(events, "close")
    require(final == close["before"] and not any(final[k] for k in ("failed", "pending_mask", "ambiguous_mask"))
            and final["pd_mask"] == 3 and close["status"] == 0 and not close["external_recovery_required"]
            and not close["retained"] and final["launch_attempts"] == final["launches"], "paired owner completion")
    require([e["passed"] for e in events if e["event"] == "guards"] == [True, True], "device guard check")
    retired_s, retired = case["retirement"][-1]
    require(all(not sessions and pages == 0 and state == "RUNNING" for sessions, pages, state in retired),
            "device owner left after retirement")
    queues, queue_hashes = queue_receipt(case)
    calls = [e for e in events if e["event"] == "call"]
    paths = {f"output/model-{r:02d}-{s:02d}.npz" for r in range(repeats) for s in range(DECODE + 1)}
    directory = evidence / "readback" / tag / case["request"]["id"]
    require(len(calls) == len(paths) and set(case["tensors"]) == paths
            and {f"output/{f.name}" for f in (directory / "output").glob("model-*.npz")} == paths,
            "full-logit capture extent")
    return dict(
        source_tag=tag, mode="fixed" if fixed else "greedy",
        scope="all-admitted-panels" if "--paired-all" in argv else "original-admitted-panels",
        receipt_sha256=digest(raw),
        manifest_sha256=digest(manifest_raw), stdout_sha256=case["stdout_sha256"],
        stderr_sha256=case["stderr_sha256"], source_sha256=[manifest["sha256"][x] for x in sources],
        owner_sha256=manifest["sha256"]["owner/libk2rt.so"],
        native_sha256=receipt["files"]["lib/libk2rt-v04-native.so"], paired_plan_sha256=plans["sha256"],
        plan_manifest_sha256=manifest["sha256"][plan_name], commands_sha256=plan["submitted_command_sha256"],
        images=image_rows, dispatch=[split_symbols(p["launches"]) for p in plan["calls"]],
        call_plan=[dict(launches=p["launch_count"], waits=p["waits"], copy_bytes=p["copy_bytes"])
                   for p in plan["calls"]],
        route=plans["expected"], original_weight_bytes=plan["weight_payload_bytes"],
        added_arenas_bytes=[a["bytes"] for a in sorted(plans["added_arenas"], key=lambda a: a["pd"])],
        added_upload_bytes=plans["uploaded_bytes"], weight_upload_bytes=before["counters"]["h2d_bytes"],
        weight_upload_ns=before["counters"]["upload_ns"], additional_guard_download_bytes=plans["guards_download_bytes"],
        status_bytes_per_decode=plans["status_download_bytes"], code_bytes=[final[k] for k in ("code_h2d_bytes", "code_d2h_bytes")],
        post_weight=counters(before["provider"]), final=counters(final), process_ns=round(case["wall_process_s"] * 1e9),
        retirement_ns=round(retired_s * 1e9), peak_host_rss_bytes=singleton(events, "process_stats")["peak_rss_bytes"],
        queue_hashes=queue_hashes, physical_queues=queues, hbm_samples=sample_hbm(case),
        requests=collect_requests(events, calls, reference, fixed), calls=[
            collect_call(i, e, case, directory, reference, baseline_bits) for i, e in enumerate(calls)],
    )


def control_row(path):
    ledger = json.loads(path.read_bytes())
    rows = [row for row in ledger["arms"] if row["source_tag"] == ORIGINAL]
    require(len(rows) == 1 and rows[0]["arm"] == "q8-fuse" and rows[0]["mode"] == "greedy"
            and ledger["fp64_reference_sha256"] == REFERENCE and ledger["weights_sha256"] == WEIGHTS,
            "incorrect Q8 control")
    return rows[0]


def original_control(evidence, current, reference):
    baseline, original_bits = read_arm(evidence, ORIGINAL, reference)
    require(baseline == current, "published Q8 control differs from original")
    raw = (evidence / "evidence" / ORIGINAL / "receipt.json").read_bytes()
    (case,) = json.loads(raw)["cases"]
    plan = singleton([json.loads(line) for line in case["stdout"].splitlines() if line.startswith("{")], "prepared")
    return original_bits, [split_symbols(p["launches"]) for p in plan["calls"]]


def collect(evidence, ref_dir, control, tags):
    require(len(tags) == len(set(tags)) and tags, "paired evidence set is empty or duplicates")
    reference = read_reference(ref_dir)
    baseline_bits, baseline_dispatch = original_control(evidence, control, reference)
    return dict(
        schema=SCHEMA, weights_sha256=WEIGHTS, fp64_reference_sha256=REFERENCE,
        fp64_call_sha256=list(CALL_HASHES), logit_vocabulary=VOCAB, fp64_rel_l2_limit=LIMIT,
        baseline_receipt_sha256=control["receipt_sha256"], baseline_dispatch=baseline_dispatch,
        candidates=[collect_candidate(evidence, tag, reference, baseline_bits) for tag in tags],
    )


def stats_for_requests(row, repeats):
    calls, requests = row["calls"], row["requests"]
    totals = {k: 0 for k in COUNTERS}
    sampled = row["hbm_samples"]
    require(len(requests) == repeats and len(calls) == repeats * (DECODE + 1)
            and sampled[0][0] == 0 and all(len(s) == 3 and min(s) >= 0 for s in sampled)
            and all(a[0] < b[0] for a, b in zip(sampled, sampled[1:])), "request or HBM sample extent")
    for r, request in enumerate(requests):
        group = calls[r * (DECODE + 1):(r + 1) * (DECODE + 1)]
        times = [c["application_ns"] for c in group]
        marks = request["ready_ns"]
        wall = request["request_wall_ns"]
        require(len(marks) == DECODE + 1 and 0 < marks[0] <= times[0] + wall - sum(times)
                and all(b - a >= gap for a, b, gap in zip(marks, marks[1:], times[1:]))
                and marks[-1] <= wall <= request["validation_session_wall_ns"]
                and times[0] == request["prefill_ns"] and sum(times[1:]) == request["decode_ns"]
                and sum(times) <= wall <= row["process_ns"], "paired request clock boundaries")
    for i, call in enumerate(calls):
        step = i % (DECODE + 1)
        chunk, graph, payload = call["counters"], call["graph"], call["unique_payload"]
        expected = row["call_plan"][step]
        require(all(0 <= graph[k] <= chunk[k] for k in COUNTERS)
                and (chunk["launches"], chunk["waits"], chunk["copy_bytes"]) == (
                    graph["launches"], graph["waits"], graph["copy_bytes"])
                and all(graph[k] == expected[k] for k in ("launches", "waits", "copy_bytes"))
                and graph["h2d_bytes"] == graph["d2h_bytes"] == graph["copy_bytes"]
                and payload["materialized_output_bytes"] == VOCAB * 4
                and payload["token_id_bytes"] == (PROMPT if not step else 1) * 4
                and 0 <= call["submit_wait_ns"] <= call["application_ns"]
                and chunk["d2h_bytes"] == graph["d2h_bytes"] + payload["materialized_output_bytes"]
                + call["diagnostic_download_bytes"]
                and chunk["h2d_bytes"] == graph["h2d_bytes"] + (payload["token_id_bytes"] + 63) // 64 * 64
                + payload["rotary_coefficient_bytes"], "full-graph transfer accounting")
        active = sum(n > 0 for n in row["route"][step]["replaced"])
        diagnostic = call["diagnostic_download_bytes"]
        size = row["status_bytes_per_decode"]
        require((active == 0 and diagnostic == 0)
                or (active == 1 and 0 < diagnostic <= size)
                or (active == 2 and diagnostic == size), "status downloads do not cover the routed step")
        for k in COUNTERS:
            totals[k] += chunk[k]
    return dict(
        process_ns=row["process_ns"], hbm_samples=len(sampled),
        sampled_peak_hbm_by_pd_bytes=[max(s[pd + 1] for s in sampled) for pd in (0, 1)],
        sampled_peak_combined_hbm_bytes=max(a + b for _, a, b in sampled),
        warm_counters=totals, request_median_ns=median(r["request_wall_ns"] for r in requests),
        first_result_median_ns=median(r["ready_ns"][0] for r in requests),
        decode_median_ns=median(r["decode_ns"] for r in requests),
        decode_calls_per_second=repeats * DECODE * 1e9 / sum(q["decode_ns"] for q in requests),
    )


def stats_for_route(row, baseline_dispatch, repeats):
    routes, candidate = row["route"], row["dispatch"]
    require(len(routes) == len(candidate) == len(baseline_dispatch) == len(row["call_plan"]) == DECODE + 1,
            "missing paired graph step")
    images = row["images"]
    bound = {(i["pd"], i["symbol"]) for i in images}
    require(len(bound) == len(images) and all((pd, name) in bound for pd in (0, 1) for name in SYMBOLS)
            and all(i["pd"] in (0, 1) and sha_field(i["sha256"])
                    and (i["engine"], i["sha256"]) == SYMBOLS.get(i["symbol"], ("cl", i["sha256"])) for i in images),
            "recorded physical engine image identity")
    for step, (route, previous, observed) in enumerate(zip(routes, baseline_dispatch, candidate, strict=True)):
        paired, recovered, physical = [], [], []
        for pd, (a, b) in enumerate(zip(previous, observed, strict=True)):
            source = a.get(SIMD_DECODE, 0)
            require(len(a) > 0 and len(b) > 0 and b.get(SIMD_PREFILL, 0) == a.get(SIMD_PREFILL, 0)
                    and all((pd, name) in bound for name in b), "prefill SIMD or admitted symbol coverage changed")
            replaced = source - b.get(SIMD_DECODE, 0)
            sdnn = b.get(PRODUCT, 0)
            total = sum(b.get(k, 0) for k in SYMBOLS)
            require(0 <= replaced <= source and (sdnn > 0) == (replaced > 0) and sdnn <= total,
                    "projection coverage does not reconcile with removed SIMD dispatch")
            recovered.append(replaced)
            paired.append(total)
            physical.append(sum(b.values()))
        require(route["replaced"] == recovered and route["paired_launches"] == paired
                and route["physical_launches"] == physical and row["call_plan"][step]["launches"] == sum(physical),
                "physical graph dispatch does not reconcile with the lowering")
        if "paired_parts" in route:
            require(len(route["paired_parts"]) == 2 and
                    all(n <= parts <= tasks for n, parts, tasks in zip(recovered, route["paired_parts"], paired,
                                                                         strict=True)), "invalid paired N parts")
    for pd, queue in enumerate(row["physical_queues"]):
        require(len(queue) == 8 and min(queue) >= 0
                and sum(queue) == repeats * sum(p["physical_launches"][pd] for p in routes),
                "original model graph and physical per-PD counters disagree")
    require(len(row["physical_queues"]) == 2 and len(row["queue_hashes"]) == 2
            and all(len(h) == 2 and all(map(sha_field, h)) for h in row["queue_hashes"]),
            "paired driver counter snapshot identities")
    return dict(
        physical_tasks_by_pd=[sum(values) for values in row["physical_queues"]],
        per_call=[dict(
            replaced=route["replaced"], original_simd=[a.get(SIMD_DECODE, 0) for a in previous],
            sdnn=[b.get(PRODUCT, 0) for b in observed], paired_launches=route["paired_launches"],
            physical_launches=route["physical_launches"],
            **({"paired_parts": route["paired_parts"]} if "paired_parts" in route else {}),
        ) for route, previous, observed in zip(routes, baseline_dispatch, candidate, strict=True)],
    )


def stats_for_logits(row, control):
    passes, errors, changed = [], [], []
    for c, q in zip(row["calls"], control["calls"][:len(row["calls"])], strict=True):
        fp64 = c["fp64"]
        n = c["different_from_q8_f32_words"]
        require(sha_field(c["npz_sha256"]) and sha_field(c["f32_sha256"])
                and type(n) is int and 0 <= n <= VOCAB and (n == 0) == (c["f32_sha256"] == q["f32_sha256"])
                and (n != 0 or fp64 == q["fp64"])
                and all(isfinite(fp64[k]) and fp64[k] >= 0 for k in ("l2", "norm_l2", "max_abs"))
                and fp64["norm_l2"] > 0 and type(fp64["top1"]) is bool and type(fp64["ordered_top5"]) is bool
                and (fp64["top1"] or not fp64["ordered_top5"]), "full logit digest or independent gate inconsistency")
        error = fp64["l2"] / fp64["norm_l2"]
        errors.append(error)
        passes.append(fp64["top1"] and error <= LIMIT)
        changed.append(n)
    require(row["mode"] == "fixed" or all(passes), "greedy run outside the reference gate")
    return dict(
        fp64_gate_passes=sum(passes), fp64_top1=sum(c["fp64"]["top1"] for c in row["calls"]),
        fp64_ordered_top5=sum(c["fp64"]["ordered_top5"] for c in row["calls"]), fp64_max_rel_l2=max(errors),
        q8_arrays_bitwise=changed.count(0), compared_arrays=len(changed),
        q8_changed_f32_words=sum(changed), compared_f32_words=len(changed) * VOCAB,
        changed_f32_words_by_call=changed,
    )


def replay(ledger, control):
    require(ledger["schema"] == SCHEMA and ledger["weights_sha256"] == WEIGHTS
            and ledger["fp64_reference_sha256"] == REFERENCE and ledger["fp64_call_sha256"] == list(CALL_HASHES)
            and ledger["logit_vocabulary"] == VOCAB and ledger["fp64_rel_l2_limit"] == LIMIT
            and ledger["baseline_receipt_sha256"] == control["receipt_sha256"], "paired model identity")
    original = calculate(control)
    baseline_dispatch = ledger["baseline_dispatch"]
    require(len(baseline_dispatch) == DECODE + 1
            and all(sum(map(sum, [group.values() for group in call])) == control["calls"][i]["graph"]["launches"]
                    for i, call in enumerate(baseline_dispatch)), "baseline graph dispatch")
    result = {}
    for row in ledger["candidates"]:
        tag, mode = row["source_tag"], row["mode"]
        require(TAG.fullmatch(tag) and tag not in result and mode in ("fixed", "greedy")
                and row["scope"] in ("original-admitted-panels", "all-admitted-panels")
                and row["owner_sha256"] == control["owner_sha256"]
                and all(sha_field(row[k]) for k in ("receipt_sha256", "manifest_sha256", "stdout_sha256",
                                                   "stderr_sha256", "owner_sha256", "native_sha256",
                                                   "plan_manifest_sha256", "paired_plan_sha256"))
                and len(row["source_sha256"]) == 4 and all(map(sha_field, row["source_sha256"]))
                and len(row["commands_sha256"]) == DECODE + 1 and all(map(sha_field, row["commands_sha256"])),
                "paired run identities")
        repeats = 1 if mode == "fixed" else 3
        timed = stats_for_requests(row, repeats)
        route = stats_for_route(row, baseline_dispatch, repeats)
        scores = stats_for_logits(row, control)
        after, warm, before = row["final"], timed["warm_counters"], row["post_weight"]
        require(after["launches"] == sum(route["physical_tasks_by_pd"])
                and len(row["added_arenas_bytes"]) == 2 and all(n > 0 for n in row["added_arenas_bytes"])
                and sum(row["added_arenas_bytes"]) == row["added_upload_bytes"]
                and row["original_weight_bytes"] == control["weight_bytes"]
                and row["weight_upload_bytes"] == row["original_weight_bytes"] + row["added_upload_bytes"]
                and before["h2d_bytes"] >= row["weight_upload_bytes"]
                and all(after[k] == before[k] + warm[k] for k in ("launches", "waits", "h2d_bytes", "copy_bytes"))
                and after["d2h_bytes"] >= before["d2h_bytes"] + warm["d2h_bytes"] + row["additional_guard_download_bytes"]
                and len(row["code_bytes"]) == 2 and row["code_bytes"][0] == row["code_bytes"][1] > 0,
                "whole-process resource and transfer reconciliation")
        result[tag] = dict(mode=mode, scope=row["scope"], **timed, **route, **scores,
                           weight_upload_bytes=row["weight_upload_bytes"],
                           added_upload_bytes=row["added_upload_bytes"], status_bytes_per_decode=row["status_bytes_per_decode"],
                           hot_status_download_bytes=sum(c["diagnostic_download_bytes"] for c in row["calls"]))
    require(result, "empty paired comparison")
    return dict(baseline=original, candidates=result)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--ledger", type=Path, default=ROOT / "docs/research/paired15.json")
    cli.add_argument("--control", type=Path, default=CONTROL)
    cli.add_argument("--evidence", type=Path, help="authorized root containing evidence/ and readback/")
    cli.add_argument("--reference", type=Path, help="authorized pinned FP64 reference directory")
    cli.add_argument("--collect", nargs="+", help="collect these paired source tags into the public ledger")
    args = cli.parse_args()
    if bool(args.evidence) != bool(args.reference) or (args.collect and not args.evidence):
        cli.error("raw verification and collection require both --evidence and --reference")
    control = control_row(args.control)
    if args.collect:
        ledger = collect(args.evidence, args.reference, control, args.collect)
        result = replay(ledger, control)
        write_ledger(args.ledger, ledger)
    else:
        ledger = json.loads(args.ledger.read_bytes())
        result = replay(ledger, control)
        if args.evidence:
            tags = [row["source_tag"] for row in ledger["candidates"]]
            require(collect(args.evidence, args.reference, control, tags) == ledger,
                    "paired public ledger differs from original evidence")
    print(json.dumps(dict(verification="original-verified" if args.evidence else "recorded replay",
                          **result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
