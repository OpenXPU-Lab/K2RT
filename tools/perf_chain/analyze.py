"""Audit K2RT v0.4 host-wall performance from window receipts, without a device."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


COUNTER_TIMES = ("launch_ns", "wait_ns", "upload_ns", "download_ns")
NESTED_COUNTS = ("launches", "launch_attempts", "waits", "copy_bytes")
DIAGNOSTIC = "per_operation_diagnostic"
TIMELINE = "original_dependency_timeline"
IDENTITY = ("hostname", "boot_id", "kernel", "driver_srcversion", "pci", "sdk", "p2p_stub")
FIXTURE = ("stage", "profile", "plan_sha256", "plan_step_sha256", "reference_sha256",
           "weights_sha256", "mixed_archive_sha256", "mixed_reference_b_pins")
ROUTE = ("native_sha256", "workers", "images", "panel", "simd_v2_review_sha256",
         "simd_v2_max_terms_per_launch", "terminal_projection_max_channels",
         "terminal_projection_tile_layouts", "inter_domain_route", "fanout", "weight_layout")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, name):
    check(type(value) is int and value >= 0, f"invalid {name}: {value!r}")
    return value


def ns(row, name):
    return integer(row[name], name)


def sha(data):
    return sha256(data).hexdigest()


def select(rows, kind, key):
    selected = {}
    for row in rows:
        if row["event"] == kind:
            index = key(row)
            check(index not in selected, f"duplicate {kind} {index}")
            selected[index] = row
    return selected


def event_ledger(case):
    logs = case.get("logs", {})
    # The controller's stdout field can begin halfway through a very large JSON line.
    # Data-parallel runs may nest one event ledger under each peer output.
    ledgers = {name: data for name, data in logs.items() if Path(name).name == "events.jsonl"}
    if not ledgers:
        stdout = case.get("stdout", "")
        if sha(stdout.encode()) == case.get("stdout_sha256"):
            ledgers["stdout"] = stdout
    check(ledgers, "missing complete event ledger (stdout tail is insufficient)")
    for name, data in sorted(ledgers.items()):
        rows = [json.loads(line) for line in data.splitlines() if line.strip()]
        if not rows or rows[0].get("event") != "prepared":
            continue
        yield name, sha(data.encode()), rows


def shape(operation):
    scalars = operation["scalars"]
    symbol = operation["symbol"]
    base = symbol.removeprefix("k2rt_v03_").removesuffix("_full")
    if base == "embed_q8" and len(scalars) == 3:
        return dict(zip(("vocabulary", "k", "tokens"), scalars))
    if (base in {"gemm_q8", "gemv_q8", "panel_0", "panel_1"}
            or symbol.startswith(("k2rt_v04_q8_simd_", "k2rt_perf_q8_"))) and len(scalars) in (3, 4):
        return dict(zip(("n", "k", "tokens", "output_pitch"), scalars))
    if base in {"attention_scores", "attention_values", "causal_softmax", "cache_append",
                "rope_k_append"} and len(scalars) == 2:
        return dict(tokens=scalars[0], past=scalars[1], context=scalars[0] + scalars[1])
    if base in {"add", "rms", "rope_q", "silu_mul"} and len(scalars) == 1:
        return dict(tokens=scalars[0])
    return dict(abi_scalars=scalars)


def metric(operation):
    elapsed = ns(operation, "host_elapsed_ns")
    counter = operation["counters"]
    result = Counter({name: ns(counter, name) for name in (*COUNTER_TIMES, *NESTED_COUNTS)})
    result["count"] = 1
    result["host_elapsed_ns"] = elapsed
    result["host_wrapper_residual_ns"] = elapsed - sum(result[n] for n in COUNTER_TIMES)
    check(result["host_wrapper_residual_ns"] >= 0, "operation native intervals exceed parent host wall")
    info = {"kind": operation["kind"]}
    if info["kind"] == "launch":
        check(result["launches"] == result["launch_attempts"] == result["waits"] == 1,
              "trace launch lacks its dedicated confirmed wait")
        check(all(counter[name] == 0 for name in ("copy_bytes", "h2d_bytes", "d2h_bytes", "upload_ns", "download_ns")),
              "unexpected transfer in a traced launch")
        geometry = shape(operation)
        pointer_bytes = [ns(ptr, "size") for ptr in operation["pointers"]]
        check(all(p["owner"] == operation["pd"] for p in operation["pointers"]), "foreign launch pointer")
        info.update(pd=operation["pd"], symbol=operation["symbol"], shape=geometry,
                    abi_scalars=operation["scalars"], pointer_span_bytes=pointer_bytes)
        result["declared_pointer_span_B"] = sum(pointer_bytes)
        if "n" in geometry:
            n, k, tokens = (geometry[name] for name in ("n", "k", "tokens"))
            result["logical_projection_terms"] = n * k * tokens
            result["logical_q8_weights_B"] = n * (k // 32) * 34
            result["logical_projection_input_B"] = k * tokens * 4
            result["logical_projection_output_B"] = n * tokens * 4
        elif "vocabulary" in geometry:
            result["logical_embedding_selected_rows_B"] = geometry["tokens"] * (geometry["k"] // 32) * 34
    elif info["kind"] == "host_staged_copy":
        check(info["kind"] == "host_staged_copy", "unknown trace operation kind")
        source, destination = operation["source"], operation["destination"]
        size = ns(source, "size")
        check(ns(destination, "size") == size == result["copy_bytes"] == counter["h2d_bytes"] == counter["d2h_bytes"],
              "copy view and staged transfer ledger mismatch")
        check(all(counter[name] == 0 for name in ("launches", "launch_attempts", "waits", "launch_ns", "wait_ns")),
              "unexpected launch/wait in staged copy")
        info.update(symbol="host_staged_copy", source_pd=source["owner"], destination_pd=destination["owner"],
                    shape={"bytes": size})
        result["staged_h2d_B"] = size
        result["staged_d2h_B"] = size
    elif info["kind"] == "wave":
        jobs = operation["launches"]
        owners = sorted({item[0] for item in jobs})
        check(result["launches"] == result["launch_attempts"] == len(jobs) and len(owners) <= result["waits"] <= len(jobs),
              "dependency wave counters disagree with its launch list")
        check(not any(result[name] for name in ("copy_bytes", "upload_ns", "download_ns")), "transfer in dependency wave")
        info.update(symbol="joined_dependency_wave", owners=owners, jobs=jobs,
                    shape=dict(launches=len(jobs), waits=result["waits"]))
    elif info["kind"] == "bridge":
        check(operation["payload"] == result["copy_bytes"] == counter["h2d_bytes"] == counter["d2h_bytes"],
              "staged bridge bytes disagree with the issued counters")
        check(not any(result[name] for name in ("launches", "launch_attempts", "waits", "launch_ns", "wait_ns")),
              "launch or wait in a staged bridge")
        copies = ns(operation, "count")
        check(copies and result["copy_bytes"], "empty staged bridge")
        result["staged_h2d_B"] = result["staged_d2h_B"] = result["copy_bytes"]
        result["copy_commands"] = copies
        info.update(symbol="host_staged_bridge_group", shape=dict(copies=copies, bytes=result["copy_bytes"]))
    else:
        raise ValueError(f"unknown trace operation kind {operation['kind']}")
    return info, result


def trace_call(call, traced, aggregate, mode):
    operations = traced["operations"]
    totals = Counter()
    launches = Counter()
    segments = defaultdict(Counter)
    seq = Counter()
    segment_order = []
    for operation in operations:
        allowed = ("wave", "bridge") if mode == TIMELINE else ("launch", "host_staged_copy")
        check(operation["kind"] in allowed, "trace kind disagrees with preparation mode")
        segment = operation.get("segment", 0)
        if not segment_order or segment != segment_order[-1]:
            segment_order.append(segment)
        check(operation["sequence"] == seq[segment], "trace sequence discontinuity")
        seq[segment] += 1
        info, values = metric(operation)
        totals.update(values)
        segments[segment].update(values)
        identity = json.dumps(info, sort_keys=True)
        aggregate[identity].update(values)
        if info["kind"] == "launch":
            launches[f"{info['pd']}:{info['symbol']}"] += 1
        elif info["kind"] == "wave":
            launches.update(f"{owner}:{symbol}" for owner, symbol, _ in info["jobs"])
    check(segment_order == list(range(len(segment_order))) and operations, "missing or reordered trace segments")
    check(launches == call["planned_launches"], "trace symbol counts differ from lowered plan")
    for name in (*NESTED_COUNTS, "launch_ns", "wait_ns"):
        check(totals[name] == call["counters"][name], f"trace and call {name} mismatch")
    for name in ("upload_ns", "download_ns"):
        check(totals[name] <= call["counters"][name], f"trace {name} exceeds whole call")
    check(totals["host_elapsed_ns"] <= call["submit_and_wait_ns"], "operation sum exceeds submit interval")
    call["trace_ns"] = totals["host_elapsed_ns"]
    call["trace_unattributed_submit_ns"] = call["submit_and_wait_ns"] - call["trace_ns"]
    call["trace_segments"] = dict(segments)
    return totals


def call_timings(row, call, totals):
    whole = call["counters"]
    span = call["submit_and_wait_ns"]
    execute = row.get("execute_counters")
    per_stage = row.get("timings_ns")
    interleaved_download = 0
    if per_stage is not None:
        call["measured_outer_ns"] = {name: integer(value, name) for name, value in per_stage.items()}
        total = sum(call["measured_outer_ns"].values())
        check(total <= call["application_ns"] - span, "outer interval sum exceeds application remainder")
        call["outer_unattributed_ns"] = call["application_ns"] - span - total
    if execute is not None:
        check(all(ns(execute, name) <= whole[name] for name in COUNTER_TIMES), "execute counter exceeds call")
        check(all(execute[name] == whole[name] for name in (*NESTED_COUNTS, "launch_ns", "wait_ns")),
              "execute counter does not cover every lowered command")
        interleaved_download = execute["d2h_bytes"] - whole["copy_bytes"]
        check(execute["h2d_bytes"] == whole["copy_bytes"] and 0 <= interleaved_download <= call.get("diagnostic_download_bytes", 0),
              "execute transfer ledger mismatch")
        if interleaved_download:
            call["interleaved_capture_download_bytes"] = interleaved_download
        if totals is not None:
            check(all(totals[name] == execute[name] for name in ("launch_ns", "wait_ns", "upload_ns")) and
                  (totals["download_ns"] <= execute["download_ns"] if interleaved_download else
                   totals["download_ns"] == execute["download_ns"]), "trace and execute counter mismatch")
    known = {name: whole[name] for name in ("launch_ns", "wait_ns")}
    copy = whole["copy_bytes"]
    transfer = {}
    for name in ("upload_ns", "download_ns"):
        if totals is not None:
            transfer[name] = totals[name]
        elif execute is not None and (name == "upload_ns" or not interleaved_download):
            transfer[name] = execute[name]
        elif not copy:
            transfer[name] = 0
    budget = span - sum(known.values())
    check(budget >= 0, "launch and wait counters exceed submit wall")
    check(sum(transfer.values()) <= budget, "native child intervals exceed submit wall")
    call["nested_execute_ns"] = {**known, **transfer}
    call["nested_outer_transfer_ns"] = {name: whole[name] - transfer[name] for name in transfer}
    if len(transfer) == 2:
        call["submit_unattributed_ns"] = budget - sum(transfer.values())
    else:
        unknown_upper_bound = sum(whole[name] for name in ("upload_ns", "download_ns") if name not in transfer)
        if execute is not None and "download_ns" not in transfer:
            unknown_upper_bound = execute["download_ns"]
        known_transfer = sum(transfer.values())
        call["copy_native_legs_ns_bound"] = [known_transfer, min(budget, known_transfer + unknown_upper_bound)]
        call["submit_unattributed_ns_bound"] = [budget - call["copy_native_legs_ns_bound"][1], budget - known_transfer]
    if per_stage is not None:
        outer_native = call["nested_outer_transfer_ns"]
        if "input_upload" in per_stage and "upload_ns" in outer_native:
            check(outer_native["upload_ns"] <= per_stage["input_upload"], "native request upload exceeds its outer interval")
        if "output_download" in per_stage and "download_ns" in outer_native:
            check(outer_native["download_ns"] <= per_stage["output_download"] + per_stage.get("diagnostic_download", 0),
                  "native request download exceeds its outer interval")


def analyze_call(row, plan):
    counters = {name: integer(value, name) for name, value in row["counters"].items()}
    launches = plan["launches"]
    check(sum(launches.values()) == plan["launch_count"] == counters["launches"] == counters["launch_attempts"],
          "planned and recorded launch counts differ")
    check(counters["copy_bytes"] == plan["copy_bytes"] and counters["waits"] == plan["waits"],
          "planned and recorded copy/wait counts differ")
    check(min(counters["h2d_bytes"], counters["d2h_bytes"]) >= counters["copy_bytes"], "copy bytes exceed transfer ledger")
    check(row.get("passed", row.get("comparison", {}).get("passed")) is True, "failed numerical comparison")
    application, submit = ns(row, "application_ns"), ns(row, "submit_and_wait_ns")
    check(0 < submit <= application, "submit wall is outside application wall")
    return dict(repeat=row["repeat"], step=row["step"], phase=row["phase"], application_ns=application,
                submit_and_wait_ns=submit, outside_execute_application_ns=application - submit,
                planned_launches=launches, counters=counters, comparison=row["comparison"],
                unique_payload=row["unique_payload"], diagnostic_download_bytes=row.get("diagnostic_download_bytes", 0),
                selected_token=row.get("selected_token"), token_ready_ns=row.get("token_ready_ns"),
                input_upload_bytes=counters["h2d_bytes"] - counters["copy_bytes"],
                output_download_bytes=counters["d2h_bytes"] - counters["copy_bytes"])


def phases(calls, groups):
    by_phase = defaultdict(list)
    for call in calls:
        by_phase[call["phase"]].append(call)
    result = {}
    for phase, selected in by_phase.items():
        totals = Counter()
        plans = Counter()
        for call in selected:
            plans.update(call["planned_launches"])
            totals.update(call["counters"])
        def column(name):
            return sum(call[name] for call in selected) if all(name in call for call in selected) else None

        application = column("application_ns")
        trace = column("trace_ns")
        nested = Counter()
        outer = Counter()
        for call in selected:
            nested.update(call["nested_execute_ns"])
            outer.update(call.get("measured_outer_ns", {}))
        copy_bound = None
        if all("copy_native_legs_ns_bound" in call for call in selected):
            copy_bound = [sum(call["copy_native_legs_ns_bound"][i] for call in selected) for i in (0, 1)]
        contributions = []
        for identity, metric in sorted(groups[phase].items(), key=lambda item: -item[1]["host_elapsed_ns"]):
            elapsed = metric["host_elapsed_ns"]
            contributions.append({**json.loads(identity), **metric, "phase_application_fraction": elapsed / application,
                                  "traced_operation_fraction": elapsed / trace})
        result[phase] = dict(calls=len(selected), application_ns=application,
                             submit_and_wait_ns=column("submit_and_wait_ns"), counters=totals, launch_counts=plans,
                             outside_execute_application_ns=column("outside_execute_application_ns"),
                             measured_outer_ns=outer, nested_execute_ns=nested,
                             outer_unattributed_ns=column("outer_unattributed_ns"), copy_native_legs_ns_bound=copy_bound,
                             input_upload_bytes=column("input_upload_bytes"), output_download_bytes=column("output_download_bytes"),
                             trace_ns=trace, trace_unattributed_submit_ns=column("trace_unattributed_submit_ns"),
                             submit_unattributed_ns=column("submit_unattributed_ns"), groups=contributions)
    return result


def generation(row, start, calls):
    application = [call["application_ns"] for call in calls]
    request = ns(row, "request_wall_ns")
    ids = row["generated_ids"]
    committed = ns(row, "committed_generated_tokens")
    check(len(application) == len(ids) == committed == ns(start, "planned_calls"), "incomplete generation")
    check(ids == [call["selected_token"] for call in calls], "call token sequence differs from generation")
    check(calls[0]["phase"] == "prefill" and all(call["phase"] == "decode" for call in calls[1:]), "incorrect phase order")
    check(application[0] == row["prefill_ns"] and sum(application[1:]) == row["decode_ns"], "application phase mismatch")
    check(request >= sum(application) == row["prefill_and_decode_application_ns"], "request wall mismatch")
    check(row["committed_decode_tokens"] == committed - 1, "decode token count mismatch")
    if "request_start_ns" in row and "request_end_ns" in row:
        check(row["request_end_ns"] - row["request_start_ns"] == request, "request timestamp mismatch")
    ready = {}
    if "first_token_ready_ns" in row and "last_token_ready_ns" in row:
        first, last = ns(row, "first_token_ready_ns"), ns(row, "last_token_ready_ns")
        begin = ns(row, "request_start_ns")
        check(begin <= first <= last <= begin + request, "token-ready timestamp outside request")
        call_ready = [call.get("token_ready_ns") for call in calls]
        if any(t is not None for t in call_ready):
            check(all(type(t) is int for t in call_ready) and call_ready[0] == first and call_ready[-1] == last and
                  call_ready == sorted(call_ready), "call token-ready timestamps disagree with request")
        ready = dict(request_ttft_ns=first - begin, request_decode_ready_ns=last - first,
                     after_last_ready_ns=begin + request - last)
    return dict(repeat=row["repeat"], input_ids=start["input_ids"], generated_ids=ids,
                prefill_application_ns=application[0], decode_application_ns=sum(application[1:]),
                request_wall_ns=request, outside_call_wall_ns=request - sum(application),
                request_start_ns=row.get("request_start_ns"), request_end_ns=row.get("request_end_ns"),
                decode_tokens=committed - 1, generated_tokens=committed,
                decode_application_tok_s=(committed - 1) * 1e9 / sum(application[1:]) if committed > 1 else None,
                request_generated_tok_s=committed * 1e9 / request,
                validation_session_wall_ns=row.get("validation_session_wall_ns"), **ready)


def analyze_ledger(rows, retired):
    prepared = rows[0]
    check(sum(row["event"] == "prepared" for row in rows) == 1, "ledger has multiple prepared identities")
    check(all(row["run_id"] == prepared["run_id"] for row in rows), "ledger mixes run IDs")
    check(prepared["cpu_operator_fallback"] is False, "CPU operator fallback present")
    check(prepared["stage"] in ("model", "mixed", "layer", "component"), "unsupported KL1 ledger stage")
    by_event = Counter(row["event"] for row in rows)
    check(by_event["workload_pass"] == by_event["close"] == 1 and not by_event["workload_error"]
          and not by_event["close_error"], "missing clean workload completion")
    close = next(row for row in rows if row["event"] == "close")
    before = close["before"]
    check(not (before["pending_mask"] or before["ambiguous_mask"] or before["failed"]), "uncertain provider state at close")
    normal_close = close["status"] == 0 and close["retained"] is False
    pinned_then_retired = (close["status"] == -3 and close["retained"] is True and close["external_recovery_required"]
                           and before["pinned_mask"] and retired)
    check(normal_close or pinned_then_retired, "provider did not close or retire as admitted")
    check(by_event["guards"] and all(row["passed"] for row in rows if row["event"] == "guards"), "guard check failed")
    key = lambda row: (row["repeat"], row["step"])
    mixed = prepared["stage"] == "mixed"
    calls = select(rows, "mixed_call" if mixed else "call", key)
    traces = select(rows, "operation_trace", key)
    plans = prepared["calls"]
    keys = [(r, s) for r in range(prepared["repetitions"]) for s in range(len(plans))]
    check(list(calls) == keys, "incomplete or unordered call ledger")
    check(set(traces) == (set(keys) if prepared["mode"] in (DIAGNOSTIC, TIMELINE) else set()), "trace coverage does not match timing mode")
    groups = defaultdict(lambda: defaultdict(Counter))
    result = []
    for index in keys:
        row = calls[index]
        if mixed:
            comparisons = row["comparisons"]
            schedule = prepared["mixed_schedule"][index[1]]
            check(len(comparisons) == row["batch_width"] and all(lane["passed"] for lane in comparisons)
                  and row["actual_greedy_tokens"] == [lane["token"] for lane in comparisons]
                  and [[lane["request"], lane["serial"]] for lane in comparisons] == schedule["lanes"]
                  and [lane["slot"] for lane in comparisons] == schedule["slots"]
                  and [lane["past"] for lane in comparisons] == schedule["histories"], "mixed lanes disagree with scheduled plan")
            row = dict(row, phase="prefill" if comparisons[0]["serial"] == 0 else "decode", comparison={"lanes": comparisons},
                       unique_payload={"input_rows": row["input_rows"], "output_rows": row["batch_width"]})
        call = analyze_call(row, plans[index[1]])
        totals = trace_call(call, traces[index], groups[call["phase"]], prepared["mode"]) if index in traces else None
        call_timings(row, call, totals)
        result.append(call)
    requests = []
    if prepared["stage"] == "model":
        repeat = lambda row: row["repeat"]
        begins, ends = (select(rows, name, repeat) for name in ("generation_begin", "generation"))
        check(set(begins) == set(ends) == set(range(prepared["repetitions"])), "incomplete request ledger")
        requests = [generation(ends[r], begins[r], [call for call in result if call["repeat"] == r]) for r in begins]
    mixed_requests = []
    if mixed:
        for row in (row for row in rows if row["event"] == "mixed_generation"):
            selected = [call for call in result if call["repeat"] == row["repeat"]]
            decode = [call for call in selected if call["phase"] == "decode"]
            check(row["scheduled_calls"] == len(selected) == len(plans) and row["committed_decode_tokens"] ==
                  sum(len(call["comparison"]["lanes"]) for call in decode) and row["decode_application_ns"] ==
                  sum(call["application_ns"] for call in decode) and row["request_wall_ns"] >=
                  sum(call["application_ns"] for call in selected), "mixed request throughput accounting mismatch")
            mixed_requests.append(row)
        check(len(mixed_requests) == prepared["repetitions"], "incomplete mixed-generation ledger")
    setup = {row["event"]: row for row in rows if row["event"] in
             ("weights_verified", "weights_upload_begin", "weights_uploaded", "images_bound", "physical_launch_views_validated")}
    return dict(prepared=prepared, setup=setup, calls=result, phases=phases(result, groups), requests=requests, mixed_requests=mixed_requests,
                close_status=close["status"])


def parallel_requests(peers):
    owners = {p["prepared"]["model_owner"]: p["requests"] for p in peers}
    check(set(owners) == {0, 1} and len(peers) == 2, "coordinated pair must identify both owners")
    result = []
    for left, right in zip(owners[0], owners[1], strict=True):
        check(left["repeat"] == right["repeat"], "coordination repeat mismatch")
        starts = [ns(peer, "request_start_ns") for peer in (left, right)]
        ends = [ns(peer, "request_end_ns") for peer in (left, right)]
        overlap = min(ends) - max(starts)
        check(overlap > 0, "requests did not overlap")
        makespan = max(ends) - min(starts)
        tokens = left["generated_tokens"] + right["generated_tokens"]
        result.append(dict(repeat=left["repeat"], generated_tokens=tokens, request_pair_ns=makespan,
                           overlap_ns=overlap, start_skew_ns=max(starts) - min(starts),
                           generated_tok_s=tokens * 1e9 / makespan))
    return result


def audit(path):
    data = path.read_bytes()
    receipt = json.loads(data)
    label = path.parent.name
    results = []
    coordinated = {}
    for case in receipt.get("cases", []):
        request = case["request"]
        samples = case.get("samples", [])
        sample_times = [t for t, _ in samples]
        sample_gaps = [b - a for a, b in zip(sample_times, sample_times[1:])]
        peak = [max(devices[pd][3] for _, devices in samples) for pd in (0, 1)] if samples else None
        context = dict(tag=label, case=request["id"], pid=case.get("pid"), args=case.get("args"),
                       controller_passed=case.get("passed", False), receipt_passed=receipt.get("passed", False),
                       process_rc=case.get("rc"), process_wall_s=case.get("wall_process_s"),
                       hardware_issued_by_pd=case.get("delta"), controller_expected_issued_by_pd=request.get("expected"),
                       hardware={key: receipt.get("first", {}).get(key) for key in IDENTITY},
                       tensor_sha256=case.get("tensors", {}), hardware_monitor_samples=len(samples),
                       sampled_peak_hbm_bytes_by_pd=peak, max_monitor_interval_ns=max(sample_gaps, default=None),
                       median_monitor_interval_ns=median(sample_gaps) if sample_gaps else None,
                       sample_protocol={k: receipt.get(k) for k in ("clock", "sample_fields")})
        try:
            check(receipt.get("passed") is True and case.get("passed") is True and case.get("rc") == 0,
                  "controller, case, or worker failed")
            if "expected" in request:
                check(case.get("delta") == request["expected"], "hardware launch counter mismatch")
                snapshots = [case[state]["devices"] for state in ("pre", "post")]
                for pd in (0, 1):
                    before, after = (snap[str(pd)]["issued_by_queue"] for snap in snapshots)
                    diffs = [y - x for x, y in zip(before, after, strict=True)]
                    check(min(diffs) >= 0 and sum(diffs) == request["expected"][pd], "raw issued counter mismatch")
            check(all(device[0:3] == ["RUNNING", "no error", 0] for _, devices in samples for device in devices),
                  "health telemetry recorded a fault")
            post_devices = case.get("post", {}).get("devices", {})
            retired = bool(post_devices) and all(
                device["state"] == "RUNNING" and device["error"] == "no error" and not device["sessions"]
                and not device["hbm_pages"] and not device["resets"] for device in post_devices.values())
            check(retired, "post-state has a live session, HBM allocation, reset or error")
            ledgers = list(event_ledger(case))
            check(ledgers, "no supported KL1 structured ledger")
            delivered = Counter()
            peer_cases = []
            for name, digest, rows in ledgers:
                analyzed = analyze_ledger(rows, retired)
                for call in analyzed["calls"]:
                    for owner_symbol, count in call["planned_launches"].items():
                        delivered[int(owner_symbol.split(":", 1)[0])] += count
                peer_cases.append(dict(context, ledger=name, ledger_sha256=digest, **analyzed))
            if "expected" in request:
                check([delivered[pd] for pd in (0, 1)] == request["expected"], "ledgers do not reconcile per-PD issued counters")
            if any(peer["prepared"].get("coordinated_data_parallel") for peer in peer_cases):
                coordinated[request["id"]] = parallel_requests(peer_cases)
            results.extend(peer_cases)
        except (ValueError, KeyError, TypeError) as error:
            results.append(dict(context, error=str(error)))
    return dict(tag=label, receipt_sha256=sha(data), cases=results, coordinated_requests=coordinated, error=receipt.get("error"))


def ms(value):
    return "—" if value is None else f"{value / 1e6:,.3f}"


def markdown(reports, limit):
    lines = ["# K2RT v0.4 性能审计", "",
             "时长均为宿主墙钟。等待包括未完成的设备工作、队列与同步开销。设备计时、物理流量与空闲率缺少直接测量。", ""]
    for report in reports:
        for case in report["cases"]:
            lines.extend([f"## {case['tag']} / {case['case']}", ""])
            if "error" in case:
                lines.extend([f"审计未通过。{case['error']}", ""])
                continue
            p = case["prepared"]
            lines.extend([f"`{p['mode']}`，`{p['profile']}`，`{p.get('workers')}`。"
                          f"实发计数 PD0/PD1 为 `{case['hardware_issued_by_pd']}`。"
                          f"轮询 HBM 峰值为 `{case['sampled_peak_hbm_bytes_by_pd']}` B。", ""])
            if case["requests"]:
                lines.extend(["| 轮次 | 预填应用 ms | TTFT ms | 解码应用 ms | 首末 token 就绪差 ms | 请求 ms | 解码 tok/s | 生成 tok/s |",
                              "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
                for r in case["requests"]:
                    rate = r["decode_application_tok_s"]
                    rate = f"{rate:.3f}" if rate is not None else "—"
                    lines.append(f"| {r['repeat']} | {ms(r['prefill_application_ns'])} | {ms(r.get('request_ttft_ns'))} | "
                                 f"{ms(r['decode_application_ns'])} | {ms(r.get('request_decode_ready_ns'))} | "
                                 f"{ms(r['request_wall_ns'])} | {rate} ({r['decode_tokens']} token) | "
                                 f"{r['request_generated_tok_s']:.3f} ({r['generated_tokens']} token) |")
                lines.append("")
            lines.extend(["| 阶段 | 应用 ms | 提交至等待 ms | SDK 提交 ms | SDK 等待 ms | H2D/D2H 字节 | Copy 字节 | Launch/Wait | 已标记墙钟 ms |",
                          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
            for phase, stats in case["phases"].items():
                c = stats["counters"]
                lines.append(f"| {phase} | {ms(stats['application_ns'])} | {ms(stats['submit_and_wait_ns'])} | "
                             f"{ms(c['launch_ns'])} | {ms(c['wait_ns'])} | {c['h2d_bytes']:,}/{c['d2h_bytes']:,} | "
                             f"{c['copy_bytes']:,} | {c['launches']:,}/{c['waits']:,} | {ms(stats['trace_ns'])} |")
            lines.append("")
            for phase, stats in case["phases"].items():
                if not stats["groups"]:
                    continue
                label = "原依赖波次与宿主桥接，波次墙钟包含组内所有流。" if p["mode"] == TIMELINE else "逐条同步，按 PD、符号和 ABI 形状聚合。"
                lines.extend([f"{phase} {label}列出前 {limit} 项。", "",
                              "| PD | 符号 | 形状 | 次数 | 墙钟 ms | 应用占比 | SDK 提交 ms | SDK 等待 ms | 跨域下载/上传 ms |",
                              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
                for g in stats["groups"][:limit]:
                    if "pd" in g:
                        pd = str(g["pd"])
                    elif "owners" in g:
                        pd = "/".join(map(str, g["owners"]))
                    elif "source_pd" in g:
                        pd = f"{g['source_pd']}→{g['destination_pd']}"
                    else:
                        pd = "—"
                    geometry = ", ".join(f"{k}={v}" for k, v in g["shape"].items())
                    lines.append(f"| {pd} | `{g['symbol']}` | {geometry} | {g['count']} | {ms(g['host_elapsed_ns'])} | "
                                 f"{g['phase_application_fraction']:.2%} | {ms(g['launch_ns'])} | {ms(g['wait_ns'])} | "
                                 f"{ms(g['download_ns'])}/{ms(g['upload_ns'])} |")
                lines.append("")
                logical_terms = sum(g.get("logical_projection_terms", 0) for g in stats["groups"])
                logical_weights = sum(g.get("logical_q8_weights_B", 0) for g in stats["groups"])
                if p["mode"] != TIMELINE:
                    lines.extend([f"{phase} 投影逻辑乘积项 {logical_terms:,}，按调用累计的 Q8 权重操作数 {logical_weights:,} B。", ""])
                lines.extend([f"{phase} 已标记区间以外的提交时间 {ms(stats['trace_unattributed_submit_ns'])} ms。", ""])
                for g in stats["groups"]:
                    if g["kind"] == "host_staged_copy":
                        lines.append(f"- PD{g['source_pd']}→PD{g['destination_pd']}，{g['count']} 次，"
                                     f"逻辑 {g['copy_bytes']:,} B，复制墙钟 {ms(g['host_elapsed_ns'])} ms，"
                                     f"内嵌 D2H/H2D {ms(g['download_ns'])}/{ms(g['upload_ns'])} ms。")
                lines.append("")
    return "\n".join(lines)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", nargs="+", type=Path)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--top", default=15, type=int)
    args = parser.parse_args()
    reports = [audit(path) for path in args.receipt]
    if args.json:
        args.json.write_text(json.dumps(reports, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.write_text(markdown(reports, args.top) + "\n", encoding="utf-8")
    if not args.json and not args.markdown:
        print(markdown(reports, args.top))
    return int(any(report["error"] or not report["cases"] or any("error" in case for case in report["cases"]) for report in reports))


if __name__ == "__main__":
    raise SystemExit(main())
