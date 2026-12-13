"""Stage an admitted native KL1 run against the frozen MiniCPM fixture."""

from argparse import ArgumentParser
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import struct
from time import perf_counter_ns

from compiler.v04.commands import Copy, Launch, Operation, View, lower
from compiler.v04.q8_panel import packed_q8_chunks
from . import archives as a, mixed_profile, output_tiles, panel, profiles, simd_plan, workers
from .barrier import ModelBarrier
from .harness import GUARD, Ledger, byte_delta, check_guards, fence_each_launch, parse_grants, plan_counts, timed_execute
from .native import Native, counter_delta


CHUNK = 1 << 20
ALTERNATE="7fea74ed32abeab327eefa213026c053f075f78087af2cafd1d593cd5d47494a"
ALT_CALLS=("8cde90b948b9036e6bea38ea83e3ee2597cea1161f4f92bf9c8aa9145a091867",
           "d09bf66f8fc7ae014dffd28d1439a101e180bcfb78073d272bbb71d8b834a5c6",
           "ce61da43cb0c89e239b3c0ff3455f5fd5f32c9945ce9559031c30d127b327632",
           "89b103f6ac54a876fe748d7ef0719573c5a9442207c2b88fc3f84d27cd662b8b")


def component(owner):
    size = 4 * a.HIDDEN
    slots = [View(owner, a.IO, i * (size + len(GUARD)), size) for i in range(3)]
    guards = [replace(view, offset=view.offset + view.size, size=len(GUARD)) for view in slots]
    capacity = {(owner, a.IO): slots[-1].offset + slots[-1].size}
    operation = Operation(owner, a.CATALOG[a.PREFIX + "add"].signature, (*slots, 1))
    expected = tuple(float(((i % 23) - 11) * 0.125 + ((i % 11) - 5) * 0.0625) for i in range(a.HIDDEN))
    fixtures = (struct.pack(f"<{a.HIDDEN}f", *((i % 23) * .125 - 1.375 for i in range(a.HIDDEN))),
                struct.pack(f"<{a.HIDDEN}f", *((i % 11) * .0625 - .3125 for i in range(a.HIDDEN))),
                b"\xa5" * size)
    return capacity, a.compile_operations([operation], capacity), tuple(zip(slots, fixtures, strict=True)), \
        guards, slots[-1], struct.pack(f"<{a.HIDDEN}f", *expected)


def layer_subset(step, weights, target):
    end = next(index for index, layer in step.layers.items() if layer == 0)
    prefix = step.operations[:end + 1]
    operands = [arg for op in prefix for arg in op.arguments if isinstance(arg, View)]
    capacity = {}
    for view in operands:
        key = target, view.allocation
        capacity[key] = max(capacity.get(key, 0), view.offset + view.size)
    required = {(v.allocation, v.offset, v.size) for v in operands if v.allocation == a.CONST}
    chosen = [w for w in weights if w.view.owner == 0 and
              (w.view.allocation, w.view.offset, w.view.size) in required]
    a.require(len(chosen) == len(required), "layer constant span is missing")
    fix = lambda view: replace(view, owner=target)
    subset = tuple(replace(op, owner=target, arguments=tuple(fix(v) if isinstance(v, View) else v for v in op.arguments))
                   for op in prefix)
    outputs = {key: fix(v) for (_, key), v in step.io.items() if key in ("token_ids", "@rope", "layer0.k_cache", "layer0.v_cache")
               and v.owner == 0}
    return capacity, a.compile_operations(subset, capacity), [replace(w, view=fix(w.view)) for w in chosen], outputs


def model_commands(step, capacities, diagnostic, compile_ops=a.compile_operations):
    if not diagnostic:
        return ((step.commands, None),)
    blocks = []
    start = 0
    for index, layer in sorted(step.layers.items()):
        operations = step.operations[start:index + 1]
        blocks.append((compile_ops(operations, capacities), (layer, operations[-1].arguments[-2])))
        start = index + 1
    if start < len(step.operations):
        blocks.append((compile_ops(step.operations[start:], capacities), None))
    return tuple(blocks)


def diagnostic_matrix(step):
    from compiler.v04.commands import Wait
    anchors=[(step.operations[i],layer) for i,layer in sorted(step.layers.items())]
    start=index=0
    batches=[]
    pending=set()
    for i,cmd in enumerate(step.commands):
        if isinstance(cmd,Wait):
            pending.discard(cmd.owner)
        if not isinstance(cmd,Launch):
            continue
        pending.add(cmd.owner)
        if index<len(anchors):
            target,layer=anchors[index]
            if (cmd.kernel.signature,cmd.arguments)==(target.signature,target.arguments):
                a.require(pending=={cmd.owner},"capture across open peer tasks")
                batches.append((step.commands[start:i+1]+(Wait(cmd.owner),),(layer,target.arguments[-2])))
                pending.clear()
                start=i+1
                index+=1
    a.require(len(batches)==len(anchors),"lost a layer boundary")
    batches.append((step.commands[start:],None))
    return tuple(batches)


def tensor_diff(actual, reference):
    import numpy as np

    a.require(actual.shape == reference.shape and np.isfinite(actual).all() and np.isfinite(reference).all(),
              "non-finite or incompatible numerical output")
    delta = actual.astype(np.float64) - reference
    return dict(values=actual.size, max_abs=float(np.abs(delta).max()),
                rel_l2=float(np.linalg.norm(delta.ravel()) / max(1e-30, np.linalg.norm(reference.ravel()))))


def rope(tokens, past):
    import numpy as np

    frequency = np.power(np.float32(5000000), -np.arange(0, a.DIM, 2, dtype=np.float32) / a.DIM)
    angles = np.arange(past, past + tokens, dtype=np.float32)[:, None] * frequency
    return np.concatenate((np.cos(angles), np.sin(angles)), axis=1).astype("<f4", copy=False).tobytes()


def inputs_step(native, io, tokens, past, coefficients=None, timing=None):
    a.require(all(type(i) is int and 0 <= i < a.VOCAB for i in tokens), "invalid token input")
    packed = struct.pack(f"<{len(tokens)}I", *tokens)
    if coefficients is None:
        coefficients = rope(len(tokens), past)
    payload = 0
    for (_, name), view in io.items():
        if name in ("token_ids", "@rope"):
            data = packed.ljust(view.size, b"\0") if name == "token_ids" else coefficients
            if timing is not None:
                begin = perf_counter_ns()
            native.upload(view, data)
            if timing is not None:
                timing["input_upload"] += perf_counter_ns() - begin
            payload += view.size
    return payload


def request_payload(tokens, output_bytes):
    return dict(token_id_bytes=4 * tokens, rotary_coefficient_bytes=4 * a.DIM * tokens,
                materialized_output_bytes=output_bytes)


def upload_weights(native, source, weights, packing, validate_panel=None, encode=None, codec=None):
    from compiler.v04 import coalesce,split
    source=coalesce.weight_source(source,weights)
    handled=split.upload_weights(native,source,weights,packing,codec[False] if codec else None,CHUNK)
    merged=frozenset()
    if any(hasattr(w,"members") for w in weights):
        from compiler.v04 import merge7
        merged=merge7.upload_weights(native,source,weights,codec[False] if codec else None,CHUNK)
    locations = {w.view: w for w in weights}
    replaced = {p.source for p in packing if p.source == p.destination}
    for weight in weights:
        if weight.view in replaced or weight.view in merged:
            continue
        source.seek(weight.file_offset)
        v = weight.view
        for offset in range(0, v.size, CHUNK):
            size = min(v.size - offset, CHUNK)
            native.upload(replace(v, offset=v.offset + offset, size=size), source.read(size))
    for panel_weights in packing:
        if panel_weights.source in handled or panel_weights.source in merged:
            continue
        target = panel_weights.destination
        if codec is not None:
            active = codec[getattr(panel_weights, "narrow", False)]
            active.upload(native,source,locations[panel_weights.source].file_offset,panel_weights,CHUNK)
            continue
        for offset, data in packed_q8_chunks(source, locations[panel_weights.source].file_offset, panel_weights.shape, CHUNK):
            if validate_panel is not None:
                validate_panel(data)
            if encode is not None:
                original = len(data)
                data = encode(data, panel_weights.shape)
                if target.size * original != len(data) * panel_weights.shape.bytes:
                    raise ValueError("weight encoding does not match the physical arena")
                offset = offset*target.size//panel_weights.shape.bytes
            native.upload(replace(target, offset=target.offset + offset, size=len(data)), data)


def run_component(native, component_args, journal, repeats, projection=False):
    _, commands, uploads, guards, output, expected = component_args
    planned = plan_counts(commands)
    for repeat in range(repeats):
        journal.add("call_begin", repeat=repeat, step=0, phase="component")
        before = native.report()
        tick = perf_counter_ns()
        for view, data in uploads:
            for offset in range(0, view.size, CHUNK):
                payload = data[offset:offset + CHUNK]
                native.upload(replace(view, offset=view.offset + offset, size=len(payload)), payload)
        start = perf_counter_ns()
        native.execute(commands)
        submitted = perf_counter_ns() - start
        actual = native.download(output)
        elapsed = perf_counter_ns() - tick
        delta = counter_delta(before, native.report())
        byte_delta(delta, planned, h2d=sum(v.size for v, _ in uploads), d2h=output.size)
        (journal.path / f"component-{repeat:02d}.f32").write_bytes(actual)
        if projection:
            import numpy as np

            stats = tensor_diff(np.frombuffer(actual, dtype="<f4").reshape(expected.shape), expected)
            comparison = dict(projection=stats, passed=stats["rel_l2"] <= 1e-3)
        else:
            comparison = dict(exact=actual == expected, passed=actual == expected,
                              expected_sha256=sha256(expected).hexdigest())
        journal.add("call", repeat=repeat, step=0, phase="component", application_ns=elapsed, submit_and_wait_ns=submitted,
                    counters=delta, unique_payload=dict(input_bytes=sum(v.size for v, _ in uploads[:-1]),
                                                        output_bytes=output.size),
                    comparison=comparison, compared_values=output.size // 4, actual_sha256=sha256(actual).hexdigest())
        check_guards(native, guards, journal)
        a.require(comparison["passed"], "single-operator comparison failed")


def run_layer(native, subset, reference, reference_root, journal, repeats, trace=False):
    import numpy as np

    _, commands, _, outputs = subset
    prompt = reference["prompt"]
    planned = plan_counts(commands)
    with np.load(reference_root / reference["calls"][0]["archive"], allow_pickle=False) as ref:
        expected = {"layer": ref["layers"][0], "k0": ref["k0"], "v0": ref["v0"]}
    targets = {"layer": next(cmd for cmd in reversed(commands) if isinstance(cmd, Launch)).arguments[-2],
               "k0": outputs["layer0.k_cache"], "v0": outputs["layer0.v_cache"]}
    io = {(view.owner, key): view for key, view in outputs.items()}
    for repeat in range(repeats):
        journal.add("call_begin", repeat=repeat, step=0, phase="layer")
        before = native.report()
        tick = perf_counter_ns()
        uploaded = inputs_step(native, io, prompt, 0)
        submitted, trace_data = timed_execute(native, commands, trace)
        result = {key: np.frombuffer(native.download(view), dtype="<f4").reshape(expected[key].shape)
                  for key, view in targets.items()}
        elapsed = perf_counter_ns() - tick
        delta = counter_delta(before, native.report())
        byte_delta(delta, planned, h2d=uploaded, d2h=sum(v.size for v in targets.values()))
        comparison = {key: tensor_diff(value, expected[key]) for key, value in result.items()}
        np.savez_compressed(journal.path / f"layer-{repeat:02d}.npz", **result)
        passed = all(entry["rel_l2"] <= .002 for entry in comparison.values())
        journal.add("call", repeat=repeat, step=0, phase="layer", application_ns=elapsed, submit_and_wait_ns=submitted,
                    counters=delta, unique_payload=request_payload(len(prompt), sum(v.size for v in targets.values())),
                    comparison=comparison, passed=passed)
        if trace_data:
            journal.add("operation_trace", repeat=repeat, step=0, operations=trace_data)
        a.require(passed, "first-layer comparison failed")


def run_model(native, steps, blocks, reference, args, journal):
    import numpy as np

    counters_expected = [plan_counts(cmd for block, _ in segments for cmd in block) for segments in blocks]
    metadata = [() for _ in steps]
    if args.matrix_terms:
        from compiler.v04.matrix import status_views
        from .matrix_codec import check_status
        metadata = [status_views(step.commands) for step in steps]
    barrier = None
    if args.barrier_dir:
        barrier = ModelBarrier(args.barrier_dir, args.model_pd, args.barrier_timeout)
    coefficients = [rope(step.tokens, step.past) for step in steps] if barrier else [None] * len(steps)
    for repeat in range(args.repeat):
        tokens = reference["prompt"]
        committed, emitted, results, stamps = 0, [], [], []
        journal.add("generation_begin", repeat=repeat, planned_calls=len(steps), input_ids=tokens)
        if barrier:
            barrier.begin(repeat)
        generation_start = perf_counter_ns()
        for index, (step, segments) in enumerate(zip(steps, blocks, strict=True)):
            call = reference["calls"][index]
            a.require(tokens == call["inputs"] and step.past == committed and step.tokens == len(tokens),
                      "committed trajectory does not match the admitted plan")
            before = native.report()
            tick = perf_counter_ns()
            timing = dict(input_upload=0, diagnostic_download=0)
            uploaded = inputs_step(native, step.io, tokens, committed, coefficients[index], timing)
            timing["input_prepare"] = perf_counter_ns() - tick - timing["input_upload"]
            execute_before = native.report()
            before_ffi = native.execution_calls
            captured, downloaded, submitted, traced = {}, 0, 0, []
            for segment, (operations, capture) in enumerate(segments):
                if args.matrix_probe:
                    from tensor.kl1_matrix.boundary import measure
                    from compiler.v04 import matrix
                    end=next(i for i,cmd in enumerate(operations)
                             if isinstance(cmd,Launch) and cmd.kernel in (matrix.SIX,matrix.SUM))+2
                    native.execute(operations[:end])
                    if index<2:
                        stats,extra=measure(native,operations[:end],args.audit_weights,args.audit_model,step.tokens)
                        downloaded+=extra
                        journal.add("projection_audit",step=index,d2h_bytes=extra,stats=stats)
                    operations=operations[end:]
                submit_ns, trace_data = timed_execute(native, operations, "wave" if args.trace_waves else args.trace_ops)
                submitted += submit_ns
                if trace_data:
                    traced.extend(dict(segment=segment, **entry) for entry in trace_data)
                if capture:
                    layer, target = capture
                    start = perf_counter_ns()
                    captured[layer] = np.frombuffer(native.download(target), dtype="<f4").reshape(step.tokens, a.HIDDEN)
                    downloaded += target.size
                    timing["diagnostic_download"] += perf_counter_ns() - start
            exec_delta = counter_delta(execute_before, native.report())
            target, = (view for (_, name), view in step.io.items() if name == "logits")
            start = perf_counter_ns()
            if getattr(args, "sharded_output", False):
                from compiler.v04.sharded_output import download
                raw = download(native, args._output_parts[index])
                a.require(len(raw) == target.size, "terminal output size changed")
            else:
                raw = native.download(target)
            if args.matrix_terms:
                downloaded += check_status(native,metadata[index],args.matrix_terms)
            if (index or getattr(args, "shared_projection_weights", False)) and getattr(args, "paired_images", None):
                status_start = perf_counter_ns() if getattr(args, "graph20_mode", None) else None
                downloaded += args._paired_plan.check(native, index)
                if status_start is not None:
                    timing["projection_status_check"] = perf_counter_ns() - status_start
            mark = perf_counter_ns()
            timing["output_download"] = mark - start - timing.get("projection_status_check", 0)
            logits = output_tiles.materialize(raw, step.output_tiles)
            timing["output_materialize"] = perf_counter_ns() - mark
            downloaded += target.size
            if args.capture_layers:
                start = perf_counter_ns()
                kv = {}
                for (_, name), view in step.io.items():
                    if name in ("layer0.k_cache", "layer0.v_cache"):
                        short = name.split(".")[1][0] + "0"
                        kv[short] = np.frombuffer(native.download(view), dtype="<f4").reshape(-1, a.KV_HEADS, a.DIM)
                        downloaded += view.size
                captured = {"layers": np.stack([captured[i] for i in sorted(captured)]), **kv}
                timing["diagnostic_download"] += perf_counter_ns() - start
            start = perf_counter_ns()
            token = int(logits[-1].argmax())
            ready = perf_counter_ns()
            timing["greedy_select"] = ready - start
            stamps.append((timing, exec_delta, ready, native.execution_calls - before_ffi))
            elapsed = ready - tick
            state = native.report()
            delta = counter_delta(before, state)
            byte_delta(delta, counters_expected[index], h2d=uploaded, d2h=downloaded)
            a.require(not (state["failed"] or state["pending_mask"] or state["ambiguous_mask"]), "unconfirmed native completion")
            committed += len(tokens)
            emitted.append(token)
            results.append((index, logits, captured, token, committed, delta, submitted, elapsed, target.size, downloaded, traced))
            tokens = [call["next_token"] if args.fixed_input else token]
            if not args.fixed_input and token != call["next_token"]:
                break
        generation_end = perf_counter_ns()
        request_wall_ns = generation_end - generation_start
        timing = dict(request_start_ns=generation_start, request_end_ns=generation_end, request_wall_ns=request_wall_ns,
                      committed_output_tokens=len(emitted), observed_prefill_ns=results[0][7],
                      observed_decode_ns=sum(meta[7] for meta in results[1:]), completed_calls=len(results))
        if barrier:
            barrier.finish(repeat, timing)
        for index, logits, captured, token, committed_history, delta, submitted, elapsed, output_bytes, downloaded, traced in results:
            step, call = steps[index], reference["calls"][index]
            with np.load(args.reference / call["archive"], allow_pickle=False) as ref:
                original = ref["logits"][-len(logits):]
                order, expected = [np.argsort(-value, axis=1, kind="stable")[:, :5] for value in (logits, original)]
                comparison = {"logits": tensor_diff(logits, original),
                              "top1_matches": int((order[:, 0] == expected[:, 0]).sum()),
                              "ordered_top5_matches": int(np.all(order == expected, axis=1).sum()),
                              "materialized_rows": len(logits)}
                if captured:
                    comparison.update({"layer_errors": [tensor_diff(measured, expected)
                                                       for measured, expected in zip(captured["layers"], ref["layers"], strict=True)],
                                       **{name: tensor_diff(captured[name], ref[name]) for name in ("k0", "v0")}})
            passed = (token == call["next_token"] and comparison["top1_matches"] == len(logits)
                      and comparison["logits"]["rel_l2"] <= .001
                      and all(record["rel_l2"] <= .002 for record in comparison.get("layer_errors", ()))
                      and all(comparison.get(name, {}).get("rel_l2", 0) <= .002 for name in ("k0", "v0")))
            np.savez_compressed(journal.path / f"model-{repeat:02d}-{index:02d}.npz", logits=logits, **captured)
            journal.add("call", repeat=repeat, step=index, phase=call["phase"], application_ns=elapsed,
                        execution_ffi_calls=stamps[index][3], timings_ns=stamps[index][0], execute_counters=stamps[index][1], token_ready_ns=stamps[index][2],
                        submit_and_wait_ns=submitted, counters=delta, committed_history=committed_history, selected_token=token,
                        unique_payload=request_payload(step.tokens, output_bytes), diagnostic_download_bytes=downloaded - output_bytes,
                        committed_output_tokens=index + 1, comparison=comparison, passed=passed)
            if traced:
                journal.add("operation_trace", repeat=repeat, step=index, operations=traced)
            if args.matrix_terms:
                accepted=(token==call["next_token"] and comparison["top1_matches"]==len(logits)
                          and comparison["logits"]["rel_l2"]<=args.matrix_limit)
                journal.add("matrix_comparison",step=index,repeat=repeat,original_gate=passed,
                            numerical_gate=accepted,fixed_input=args.fixed_input,limit=args.matrix_limit)
                if not args.fixed_input:
                    a.require(accepted,"matrix numerical comparison failed")
            elif getattr(args, "s4_study", None) or (getattr(args, "paired_images", None) and args.fixed_input):
                journal.add("external_comparison_required", step=index, repeat=repeat, q8_gate=passed)
            else:
                a.require(passed, "whole-model numerical comparison failed")
        times = [record[7] for record in results]
        journal.add("fixed_trajectory" if args.fixed_input else "generation", repeat=repeat, mode=timing_mode(args),
                    prefill_ns=times[0], decode_ns=sum(times[1:]), generated_ids=emitted, prompt_rows=len(reference["prompt"]),
                    committed_decode_tokens=len(emitted) - 1, committed_generated_tokens=len(emitted),
                    prefill_and_decode_application_ns=sum(times),
                    request_start_ns=generation_start, request_end_ns=generation_end, request_wall_ns=request_wall_ns,
                    first_token_ready_ns=stamps[0][2], last_token_ready_ns=stamps[-1][2],
                    validation_session_wall_ns=perf_counter_ns() - generation_start,
                    decode_tokens_per_s=(len(emitted) - 1) * 1e9 / sum(times[1:]) if len(emitted) > 1 else None,
                    generated_tokens_per_s=len(emitted) * 1e9 / request_wall_ns)


def run_mixed(native, batches, blocks, reference, reference_b, args, journal):
    import numpy as np

    refs = {"A": (reference, args.reference), "B": (reference_b, args.reference_b)}
    details = [(batch, segments, plan_counts(cmd for group, _ in segments for cmd in group))
               for batch, segments in zip(batches, blocks, strict=True)]
    for repeat in range(args.repeat):
        slots, results = {}, []
        journal.add("mixed_begin", repeat=repeat, planned_turns=len(batches))
        request_start = perf_counter_ns()
        for index, (batch, segments, counts) in enumerate(details):
            step = batch.step
            prefill = batch.lanes[0][1] == 0
            if prefill:
                request, _ = batch.lanes[0]
                tokens = refs[request][0]["prompt"]
                a.require(batch.slots[0] not in slots or index == 7, "refusing overwrite of live KV slot")
                coefficients = rope(step.tokens, 0)
            else:
                tokens = []
                for slot, (request, serial), history in zip(batch.slots, batch.lanes, batch.histories, strict=True):
                    old_request, old_serial, old_history, token = slots[slot]
                    a.require((request, serial - 1, history) == (old_request, old_serial, old_history),
                              "KV slot owner or committed length mismatch")
                    tokens.append(token)
                coefficients = b"".join(rope(1, history) for history in batch.histories)
            a.require(tokens == batch.receipt["tokens"], "actual committed tokens left the pinned mixed schedule")
            before = native.report()
            start = perf_counter_ns()
            uploaded = inputs_step(native, step.io, tokens, 0, coefficients)
            downloaded, submitted, layers, trace = 0, 0, {}, []
            for segment, (commands, capture) in enumerate(segments):
                submit_ns, trace_data = timed_execute(native, commands, args.trace_ops)
                submitted += submit_ns
                trace.extend(dict(segment=segment, **item) for item in trace_data)
                if capture:
                    layer, output = capture
                    layers[layer] = np.frombuffer(native.download(output), dtype="<f4").reshape(step.tokens, a.HIDDEN)
                    downloaded += output.size
            target, = (view for (_, name), view in step.io.items() if name == "logits")
            logits = output_tiles.materialize(native.download(target), step.output_tiles)
            downloaded += target.size
            choices = [int(row.argmax()) for row in logits]
            a.require(len(choices) == len(batch.lanes), "logits lost an independent request")
            snapshots = {}
            if args.capture_layers:
                for (_, name), view in step.io.items():
                    if name.endswith(("/layer0.k_cache", "/layer0.v_cache")):
                        row, cache = name.split("/", 1)
                        key = "k0" if cache.endswith("k_cache") else "v0"
                        snapshots[f"{row}_{key}"] = np.frombuffer(native.download(view), dtype="<f4").reshape(-1, a.KV_HEADS, a.DIM)
                        downloaded += view.size
                snapshots["layers"] = np.stack([layers[layer] for layer in sorted(layers)])
            elapsed = perf_counter_ns() - start
            after = native.report()
            delta = counter_delta(before, after)
            byte_delta(delta, counts, h2d=uploaded, d2h=downloaded)
            a.require(not (after["failed"] or after["pending_mask"] or after["ambiguous_mask"]), "unconfirmed batched completion")
            for slot, (request, serial), past, token in zip(batch.slots, batch.lanes, batch.histories, choices, strict=True):
                slots[slot] = request, serial, past + (step.tokens if prefill else 1), token
            results.append((batch, logits, choices, snapshots, delta, elapsed, submitted, trace))
            if choices != [row["token"] for row in batch.receipt["rows"]]:
                break
        request_wall = perf_counter_ns() - request_start
        for index, (batch, logits, choices, snapshots, delta, elapsed, submitted, trace) in enumerate(results):
            comparisons = []
            for row, ((request, serial), token) in enumerate(zip(batch.lanes, choices, strict=True)):
                oracle, folder = refs[request]
                call = oracle["calls"][serial]
                with np.load(folder / call["archive"], allow_pickle=False) as data:
                    expected = data["logits"][-1]
                    values = tensor_diff(logits[row], expected)
                    checks = dict(request=request, serial=serial, token=token, slot=batch.slots[row],
                                  past=batch.histories[row], logits=values, top1=token == call["next_token"])
                    if snapshots:
                        if serial == 0:
                            layers = snapshots["layers"]
                        else:
                            layers = snapshots["layers"][:, row:row + 1]
                        checks["layers"] = [tensor_diff(actual, ref) for actual, ref in zip(layers, data["layers"], strict=True)]
                        checks["kv"] = {kind: tensor_diff(snapshots[f"{row}_{kind}"], data[kind]) for kind in ("k0", "v0")}
                checks["passed"] = (checks["top1"] and values["rel_l2"] <= .001 and
                                    all(m["rel_l2"] <= .002 for m in checks.get("layers", ())) and
                                    all(m["rel_l2"] <= .002 for m in checks.get("kv", {}).values()))
                comparisons.append(checks)
            passed = all(row["passed"] for row in comparisons)
            np.savez_compressed(journal.path / f"mixed-{repeat:02d}-{index:02d}.npz", logits=logits, **snapshots)
            journal.add("mixed_call", repeat=repeat, step=index, application_ns=elapsed, submit_and_wait_ns=submitted,
                        counters=delta, batch_width=len(batch.lanes), input_rows=batch.step.tokens,
                        actual_greedy_tokens=choices, comparisons=comparisons, passed=passed)
            if trace:
                journal.add("operation_trace", repeat=repeat, step=index, operations=trace)
            a.require(passed, "mixed work changed independently checked logits or KV")
        a.require(len(results) == len(batches), "mixed schedule ended early")
        decode = [row for row in results if row[0].lanes[0][1] != 0]
        emitted, decode_ns = sum(len(row[2]) for row in decode), sum(row[5] for row in decode)
        paired = [row for row in decode if len(row[2]) == 2]
        paired_tokens, paired_ns = sum(len(row[2]) for row in paired), sum(row[5] for row in paired)
        journal.add("mixed_generation", repeat=repeat, mode=timing_mode(args), request_wall_ns=request_wall,
                    scheduled_calls=len(results), mixed_calls=len(paired),
                    decode_application_ns=decode_ns, committed_decode_tokens=emitted,
                    committed_output_tokens=sum(len(row[2]) for row in results),
                    decode_tokens_per_s=emitted * 1e9 / decode_ns,
                    mixed_decode_application_ns=paired_ns, committed_mixed_decode_tokens=paired_tokens,
                    mixed_decode_tokens_per_s=paired_tokens * 1e9 / paired_ns)


def command_digest(commands):
    serialized = []
    for cmd in commands:
        if isinstance(cmd, Launch):
            positional = [vars(v) if isinstance(v, View) else v for v in cmd.arguments]
            serialized.append(("launch", cmd.owner, cmd.kernel.symbol, positional))
        elif isinstance(cmd, Copy):
            serialized.append(("copy", vars(cmd.source), vars(cmd.destination)))
        else:
            serialized.append(("wait", cmd.owner))
    return sha256(json.dumps(serialized, sort_keys=True).encode()).hexdigest()


def timing_mode(args):
    if args.matrix_probe:
        return "projection_boundary"
    if args.trace_waves:
        return "original_dependency_timeline"
    if args.trace_ops:
        return "per_operation_diagnostic"
    return "layer_diagnostic" if args.capture_layers else "tail_wait"


def verify_xdnn_mapping(expected, soname="libxpuapi.so"):
    """Verify the actual executable mapping used for the timing profile."""
    mapped = set()
    for line in Path("/proc/self/maps").read_text(encoding="utf8", errors="surrogateescape").splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or "x" not in fields[1]:
            continue
        path = Path(fields[5])
        if not (path.name == soname or path.name.startswith(soname + ".")):
            continue
        major, minor = (int(part, 16) for part in fields[3].split(":"))
        with path.open("rb") as library:
            state = os.fstat(library.fileno())
            identity = (state.st_dev, state.st_ino)
            a.require(identity == (os.makedev(major, minor), int(fields[4])), f"stale {soname} library mapping")
            if identity not in mapped:
                a.require(a.file_hash(library) == expected, f"{soname} timing profile does not match loaded library")
                mapped.add(identity)
    a.require(len(mapped) == 1, f"expected one executable {soname} mapping")


def prepare(args):
    from compiler.v04.matrix_usage import inventory
    images = a.load_images(args.assets)
    panel_gather = [] if getattr(args, "graph20_panel_gather", None) else None

    def include_images(additional):
        # Each catalog is pinned independently. A second definition must
        # never replace a previously verified entry before native.bind.
        conflict = images.keys() & additional.keys()
        a.require(not conflict, f"duplicate catalog symbols: {sorted(conflict)}")
        images.update(additional)
    registry = tuple(a.CATALOG.values())
    simd = physical = None
    if args.simd_v2:
        from compiler.v04 import q8_simd_v2

        simd = q8_simd_v2
        if args.lane_weights:
            from compiler.v04 import q8_lanes
            simd = q8_lanes.Projection(args.lane_weights)
        physical = simd
        if getattr(args, "s4_study", None) == "packed":
            from compiler.v04.block15 import Signed4
            physical = Signed4()
        candidates = {kernel.symbol.rsplit("_", 1)[1]: kernel for kernel in physical.KERNELS}
        include_images(simd_plan.load_images(args.simd_v2, args.simd_v2_review_sha, candidates,
                                             contract=physical if args.lane_weights else None))
        if getattr(physical, "bfcode", False):
            # Compile placements in compact units, then rewrite every affected pointer.
            simd = q8_lanes.Projection("interleave")
        registry += tuple(simd.KERNELS)
    if args.panel != "off":
        include_images(panel.load_images(args.assets))
        registry += panel.KERNELS
    if args.workers == "full":
        include_images(workers.load_images(args.assets))
        registry += workers.KERNELS
    if args.tile_output:
        registry = output_tiles.adapt_registry(registry)

    def compile_ops(ops, capacities):
        available = a.FEATURES | simd.FEATURES if simd else a.FEATURES
        return lower(ops, registry, capacities, {owner: available for owner, _ in capacities})

    def simd_steps(steps, capacities):
        def eligible(args_tuple):
            return simd.eligible(*args_tuple[-3:], args.simd_max_terms)

        def specialize(op):
            return simd.specialize_projection(op, args.simd_max_terms)

        return simd_plan.resident_projection_plan(steps, capacities, simd.RAW, eligible, specialize, compile_ops,
                                                   layout=simd.PANEL.layout[0])

    packing = ()
    weights, reference, steps, blocks, subset = (), None, (), (), None
    mixed_b, mixed_pins = None, None
    if args.stage != "component" or args.projection:
        a.require(args.reference is not None and args.weights is not None, "this stage requires weights and reference")
        if args.alternate:
            reference=json.loads(a.checked(args.reference/"run.json",ALTERNATE))
            a.require(reference["backend"]=="direct_float64_oracle" and reference["weights_sha256"]==a.WEIGHTS
                      and len(reference["calls"])==len(ALT_CALLS),"secondary history identity")
            for i,(call,pin) in enumerate(zip(reference["calls"],ALT_CALLS,strict=True)):
                a.require(call["archive"]==f"call-{i:02d}.npz","secondary history path")
                a.checked(args.reference/call["archive"],pin)
        else:
            reference = a.load_reference(args.reference)
    if args.stage == "component":
        if args.projection:
            subset = workers.fixture_plan(args.on_pd, args.projection, GUARD, compile_ops)
        else:
            subset = component(args.on_pd) if args.panel == "off" else panel.fixture(args.on_pd, args.panel, GUARD)
        capacities, calls = subset[0], (subset[1],)
    elif args.stage == "mixed":
        capacities, subset, weights, mixed_receipt = mixed_profile.prepare(args.assets, reference, args.mixed_calls,
                                                                          args.tile_output, compile_ops)
        mixed_b, mixed_pins = mixed_profile.load_b(args.reference_b, args.reference_b_sha256, mixed_receipt)
        a.require(args.preflight or mixed_b is not None, "mixed execution requires the independent --reference-b")
        steps = tuple(batch.step for batch in subset)
        if simd:
            steps, capacities, packing = simd_steps(steps, capacities)
            subset = tuple(replace(batch, step=step) for batch, step in zip(subset, steps, strict=True))
        blocks = tuple(model_commands(step, capacities, args.capture_layers, compile_ops) for step in steps)
        if args.trace_ops:
            blocks = tuple(tuple((fence_each_launch(commands), capture) for commands, capture in block) for block in blocks)
        calls = tuple(tuple(cmd for block, _ in segments for cmd in block) for segments in blocks)
    else:
        capacities, steps, weights = (profiles.single_last(args.assets) if args.profile == "single-last"
                                      else a.load_plan(args.assets, args.profile))
        if args.stage == "layer":
            subset = layer_subset(steps[0], weights, args.on_pd)
            capacities, commands, weights, _ = subset
            if simd:
                ops = tuple(Operation(cmd.owner, cmd.kernel.signature, cmd.arguments) for cmd in commands
                            if isinstance(cmd, Launch))
                seed = replace(steps[0], operations=ops, layers={len(ops) - 1: 0})
                (planned,), capacities, packing = simd_steps((seed,), capacities)
                commands = planned.commands
                subset = (capacities, commands, weights, subset[-1])
            elif args.panel == "prefill":
                ops = tuple(Operation(cmd.owner, cmd.kernel.signature, cmd.arguments) for cmd in commands
                            if isinstance(cmd, Launch))
                (new_ops,), capacities, packing = panel.prepare_calls((ops,), capacities, ("prefill",), args.panel)
                commands = compile_ops(new_ops, capacities)
                subset = (capacities, commands, weights, subset[-1])
            elif args.workers == "full":
                ops = tuple(Operation(cmd.owner, cmd.kernel.signature, cmd.arguments) for cmd in commands
                            if isinstance(cmd, Launch))
                commands = compile_ops(ops, capacities)
                subset = (capacities, commands, weights, subset[-1])
            if args.trace_ops:
                commands = fence_each_launch(commands)
                subset = (capacities, commands, weights, subset[-1])
            calls = (commands,)
        else:
            steps = steps[:args.steps]
            ops = tuple(s.operations for s in steps)
            if args.panel != "off":
                phases = tuple(reference["calls"][i]["phase"] for i in range(len(steps)))
                ops, capacities, packing = panel.prepare_calls(ops, capacities, phases, args.panel)
            if args.panel != "off" or args.workers == "full" or args.tile_output:
                steps = tuple(replace(step, operations=commands, commands=compile_ops(commands, capacities))
                              for step, commands in zip(steps, ops, strict=True))
            if args.tile_output:
                tiled = (output_tiles.tile_step(step, args.tile_output) for step in steps)
                steps = tuple(replace(step, operations=commands, commands=compile_ops(commands, capacities), output_tiles=layout)
                              for step, (commands, layout) in zip(steps, tiled, strict=True))
            if args.model_pd is not None:
                capacities, steps, weights = profiles.move_single_owner(capacities, steps, weights, args.model_pd, compile_ops)
            if simd:
                steps, capacities, packing = simd_steps(steps, capacities)
            if args.fanout:
                from compiler.v04.fanout import partition
                steps, capacities, weights, packing = partition(steps, capacities, weights, packing,
                                                               simd.KERNELS, args.simd_max_terms, mode=args.fanout,
                                                               min_peer_bytes=args.min_peer_bytes, shared_scales=args.shared_scales,
                                                               panel_gather=panel_gather)
                if panel_gather and any(record["split_launches"] for record in panel_gather):
                    from compiler.v04.matrix import catalog

                    include_images(catalog(args.graph20_panel_gather, sum_only=True))
            if args.secondary:
                from compiler.v04.constant_layout import retile
                secondary = q8_lanes.Projection("narrow_il")
                candidates = {k.symbol.rsplit("_",1)[1]:k for k in secondary.KERNELS}
                include_images(simd_plan.load_images(args.secondary,args.secondary_pin,candidates,contract=secondary))
                steps, packing = retile(steps,capacities,packing,simd,secondary)
            if getattr(args, "s4_study", None) == "packed":
                from compiler.v04.constant_layout import resize_constants
                steps, capacities, weights, packing = resize_constants(steps, capacities, weights, packing, simd, physical, 18)
                simd = physical
            elif physical is not simd:
                from compiler.v04.constant_layout import expand_constants
                steps, capacities, weights, packing = expand_constants(steps, capacities, weights, packing, simd, physical)
                simd = physical
            if args.aux_images:
                from compiler.v04 import tiled_ops
                from compiler.v04.commands import check_launch
                if args.row_gate:
                    include_images(tiled_ops.catalog(args.aux_images,"epilogue",args.row_gate))
                if args.row_norm:
                    include_images(tiled_ops.catalog(args.aux_images,"norm",args.row_norm))
                if args.tiled_score:
                    from tensor.kl1_score import program
                    include_images(program.catalog(args.aux_images/"score"))
                def adapt(cmd):
                    if not isinstance(cmd,Launch):
                        return cmd
                    name=cmd.kernel.symbol
                    if name==a.PREFIX+"silu_mul" and args.row_gate:
                        cmd=tiled_ops.rewrite(cmd,"epilogue",args.row_gate,a.FFN)
                    elif name==a.PREFIX+"rms" and args.row_norm:
                        cmd=tiled_ops.rewrite(cmd,"norm",args.row_norm,a.HIDDEN)
                    elif args.tiled_score and name in (a.PREFIX+"attention_scores",a.PREFIX+"attention_values"):
                        cmd=program.rewrite(cmd,a.HEADS,a.KV_HEADS,a.DIM,a.DIM**-0.5)
                    check_launch(cmd,cmd.kernel,capacities)
                    return cmd
                steps=tuple(replace(st,commands=tuple(map(adapt,st.commands))) for st in steps)
            if getattr(args, "paired_images", None):
                from compiler.v04 import paired_graph15
                from compiler.v04 import paired_images15
                use_stream = getattr(args, "stream16", False)
                row_policy = None
                if use_stream:
                    from compiler.v04 import stream16

                    include_images(stream16.catalog(args.paired_images))
                else:
                    include_images(paired_images15.catalog(args.paired_images))
                if getattr(args, "row_profile17", None):
                    from compiler.v04.shared17 import row_backend
                    from compiler.v04.row_policy17 import RowPolicy

                    row_policy = RowPolicy(json.loads(args.row_profile17.read_bytes()))
                    a.require(row_policy.variant == args.multi17_variant, "row policy and native arithmetic variant differ")
                    args._row_policy17 = row_policy
                    row_engine = row_backend(args.multi17_variant)
                    include_images(row_engine.catalog(args.multi17_images))
                if getattr(args, "exact17_images", None):
                    from compiler.v04 import shared17_exact

                    include_images(shared17_exact.catalog(args.exact17_images))
                graph20_options = None
                if getattr(args, "graph20_mode", None):
                    from compiler.v04.graph20 import Graph20
                    from compiler.v04.policy20 import Policy

                    budget = tuple(args.graph20_budget)
                    policy21 = None
                    if getattr(args, "graph21", None):
                        from compiler.v04.policy21 import Policy21

                        policy21 = Policy21(args.graph21, budget)
                    graph20_options = Graph20(args.graph20_mode, Policy(args.graph20_mode, budget),
                                              fast_pack=getattr(args, "graph20_fast_pack", False), policy21=policy21)
                plan = paired_graph15.lower(steps, capacities, weights, packing, simd,
                                            all_panels=args.paired_all, stream16=use_stream,
                                            stream16_reuse=getattr(args, "stream16_reuse", False),
                                            shared_weights=getattr(args, "shared_projection_weights", False),
                                            row_tile=row_policy, exact_prefill=bool(getattr(args, "exact17_images", None)),
                                            multi_variant=getattr(args, "multi17_variant", "paired"), graph20=graph20_options)
                if graph20_options is not None:
                    include_images(graph20_options.catalog(args.graph20_images, plan.graph20["providers"]))
                if use_stream:
                    a.require(bool(plan.constants), "stream16 found no admissible projection")
                if getattr(args, "shared_projection_weights", False):
                    from compiler.v04 import shared17

                    plan, weights = shared17.compact(plan, weights, packing)
                    packing = ()
                args._paired_plan = plan
                steps, capacities = plan.steps, plan.capacities
            blocks = tuple(model_commands(step, capacities, args.capture_layers and not args.matrix_terms, compile_ops) for step in steps)
            if args.trace_ops:
                blocks = tuple(tuple((fence_each_launch(commands), capture) for commands, capture in block) for block in blocks)
            calls = tuple(tuple(cmd for block, _ in segments for cmd in block) for segments in blocks)
    chunk_layouts={}
    card_decision=None
    if args.matrix_terms:
        from compiler.v04 import matrix
        include_images(matrix.catalog(args.matrix_images))
        from compiler.v04 import coalesce,split
        lower_matrix=matrix.compile_matrix
        options={}
        if args.matrix_policy=="coalesce":
            lower_matrix=coalesce.compile
            options["allow_changed_weight_scale"]=True
        if args.matrix_policy=="split":
            lower_matrix=split.compile
        if args.auto_card:
            from compiler.v04 import auto_card
            steps,capacities,weights,packing,chunk_layouts,card_decision=auto_card.plan(
                steps,capacities,weights,packing,simd.KERNELS,args.simd_max_terms,
                args.stacked_terms,args.wide_terms,reuse=not args.no_reuse,full_depth=args.full_depth,rect_mode=args.rect,
                merge=args.merge,schedule=args.schedule,join_rows=args.join_rows)
        else:
            steps,capacities,weights,packing = lower_matrix(
                steps,capacities,weights,packing,simd.KERNELS,args.matrix_terms,
                short=not args.matrix_long,reuse=not args.no_reuse,**options)
        if args.stacked_terms:
            from compiler.v04 import stacked
            include_images(stacked.image(args.matrix_images.parent/"stacked"/"cold-a"))
            if not args.auto_card:
                steps,capacities=stacked.transform(steps,capacities,args.stacked_terms)
        if args.stack_chunks and not args.auto_card:
            from compiler.v04 import chunk_stack
            skipped=set() if args.shared_scales else {w.view for w in weights if isinstance(w,split.SplitWeight)}
            steps,capacities,chunk_layouts=chunk_stack.transform(steps,capacities,args.stacked_terms,excluded_weights=skipped)
            a.require(chunk_layouts,"no eligible output-channel chunks")
        if args.wide_terms:
            from compiler.v04 import wide
            include_images(wide.image(args.matrix_images.parent/"wide_sum"/"cold-a"))
            if not args.auto_card:
                steps,capacities=wide.transform(steps,capacities,args.wide_terms)
        if args.merge:
            from compiler.v04 import merge7
            include_images(merge7.image(args.matrix_images.parent/"merge7-general"/"cold-a"))
        if args.join_rows and not args.auto_card:
            steps = wide.join_rows(steps, capacities)
        if args.vec:
            from compiler.v04 import vector7
            include_images(vector7.images(args.matrix_images.parent/"vec7"/"cold-a"))
            steps=vector7.transform(steps,capacities)
        if args.rect:
            from compiler.v04 import rect
            include_images(rect.image(args.matrix_images.parent/"compact7"/"rect"/"cold-a"))
        if getattr(args, 'mac14', None):
            from compiler.v04 import mac14
            if args.mac14_pipe:
                from compiler.v04 import mac14_pipe
                verified = mac14_pipe.image(args.mac14, args.mac14_pipe, batch_directory=args.mac14_batch,
                                               dual_directory=args.mac14_dual)
                include_images(verified)
                if args.mac14_profile:
                    from compiler.v04 import mac14_policy
                    pins = {name: verified[op.symbol][0]["sha256"]
                            for name, op in mac14_policy.NATIVE.items() if op.symbol in verified}
                    pins["xdnn"] = args.xdnn_sha256
                    choices = mac14_policy.decide(json.loads(args.mac14_profile.read_bytes()), pins)
                    steps, capacities = mac14_policy.transform(steps, capacities, choices)
                else:
                    steps, capacities = mac14_pipe.transform(
                        steps, capacities, batch=bool(args.mac14_batch), dual=bool(args.mac14_dual))
            else:
                steps, capacities = mac14.transform(steps, capacities)
                include_images(mac14.image(args.mac14))
            if args.mac14_fold:
                from compiler.v04 import mac14_fold
                steps, capacities = mac14_fold.transform(steps, capacities)
                include_images(mac14_fold.image(args.mac14_fold))
            if getattr(args, "fast16_rect_mac", False):
                from compiler.v04 import fast16_rect
                steps, capacities = fast16_rect.transform(steps, capacities)
        if args.fold_k:
            from compiler.v04 import fold
            include_images(fold.image(args.matrix_images/"folded"))
            steps,capacities=fold.transform(steps,capacities,args.fold_k)
        if args.matrix_probe:
            from compiler.v04.commands import Wait
            def boundary(st):
                i=next(i for i,cmd in enumerate(st.commands)
                       if isinstance(cmd,Launch) and cmd.kernel in (matrix.SIX,matrix.SUM))
                # Move the original fence if no later same-stream work intervenes.
                pd=st.commands[i].owner
                tail=list(st.commands[i+1:])
                for pos,item in enumerate(tail):
                    if isinstance(item,(Launch,Wait)) and item.owner==pd:
                        if isinstance(item,Wait):
                            tail.pop(pos)
                        break
                return replace(st,commands=st.commands[:i+1]+(Wait(pd),)+tuple(tail))
            steps=tuple(map(boundary,steps))
        if args.trace_ops:
            steps=tuple(replace(st,commands=fence_each_launch(st.commands)) for st in steps)
        if getattr(args, "sharded_output", False):
            from compiler.v04 import sharded_output
            steps, args._output_parts = sharded_output.transform(steps, capacities)
        blocks=tuple(diagnostic_matrix(step) if args.capture_layers else ((step.commands,None),) for step in steps)
        calls=tuple(tuple(cmd for block,_ in batches for cmd in block) for batches in blocks)
    kernels = {(cmd.owner, cmd.kernel.symbol): cmd.kernel for commands in calls for cmd in commands
               if isinstance(cmd, Launch) and cmd.kernel.symbol!="xdnn_i8_products"}
    guards = [View(owner, arena, size, len(GUARD)) for (owner, arena), size in sorted(capacities.items())]
    internal_guards = subset[3][:-1] if args.stage == "component" else []
    guards.extend(internal_guards)
    a.require(args.panel == "off" or any(k[1].startswith(a.PREFIX + "panel_") for k in kernels),
              "the selected phase has no compatible panel projection")
    merged_bytes = sum(w.view.size for w in weights if hasattr(w,"members")) if args.merge else 0
    additional_bytes = sum(p.destination.size for p in packing if p.source != p.destination)
    plan_source = "single" if args.projection or args.profile == "single-last" else args.profile
    planned = dict(stage=args.stage, profile=args.profile, mode=timing_mode(args),
                   matrix_terms=args.matrix_terms, fixed_input=args.fixed_input,matrix_policy=args.matrix_policy,fold_k=args.fold_k,stacked_terms=args.stacked_terms,wide_terms=args.wide_terms,
                   chunks=[(vars(v),layout.outputs,layout.channels_per_chunk,vars(layout.data)) for v,layout in chunk_layouts.items()],
                   row_gate=args.row_gate,row_norm=args.row_norm,tiled_score=args.tiled_score,
                   matrix_reuse=not args.no_reuse, matrix_short=not args.matrix_long,
                   numerical_contract="s4-k32-fp16-factor-f32-ordered-" + args.s4_study if getattr(args, "s4_study", None) else "approximate-fp32-scaled-int8-products" if args.matrix_terms else "original",
                   matrix_validation_limit=args.matrix_limit, resident_images=args.resident,
                   model_owner=args.model_pd, coordinated_data_parallel=args.barrier_dir is not None,
                   workers=args.workers, projection_fixture=args.projection,
                   panel=args.panel, panel_packed_spans=len(packing), panel_additional_weight_bytes=additional_bytes,
                   panel_weight_bytes=sum(p.destination.size for p in packing)+merged_bytes,
                   merged_weight_bytes=merged_bytes,vector_encoder=args.vec,joined_rows=args.join_rows,
                   secondary_pin=args.secondary_pin,
                   narrow_weight_bytes=sum(p.destination.size for p in packing if getattr(p, "narrow", False)),
                   rectangular_contract=args.rect,card_decision=card_decision,effective_shared_scales=bool(args.shared_scales or card_decision),
                   fanout=args.fanout, min_peer_bytes=args.min_peer_bytes, shared_scales=args.shared_scales, weight_layout="int8-planes" if args.matrix_terms else (simd.PANEL.layout[0] if simd else None),
                   simd_v2_review_sha256=args.simd_v2_review_sha,
                   simd_v2_max_terms_per_launch=args.simd_max_terms,
                   terminal_projection_max_channels=args.tile_output,
                   terminal_projection_tile_layouts=[[vars(tile) for tile in step.output_tiles] for step in steps],
                   mixed_archive_sha256=mixed_profile.RECEIPT if args.stage == "mixed" else None,
                   mixed_reference_b_pins=mixed_pins,
                   mixed_schedule=[dict(lanes=batch.lanes, slots=batch.slots, histories=batch.histories)
                                   for batch in subset] if args.stage == "mixed" else None,
                   image_catalog_sha256=a.IMAGE_CATALOG,
                   plan_sha256=a.PLANS[plan_source] if reference else None,
                   last_row_reference_plan_sha256=a.PLANS["last"] if args.profile == "single-last" else None,
                   plan_step_sha256=[step.digest for step in steps] if reference else [],
                   plane_inventory=[inventory(cmds) for cmds in calls] if args.auto_card else [],
                   submitted_command_sha256=[command_digest(cmds) for cmds in calls],
                   weights_sha256=a.WEIGHTS if reference else None, reference_sha256=(ALTERNATE if args.alternate else a.REFERENCE) if reference else None,
                   repetitions=args.repeat, allocations=[dict(owner=owner, slot=slot, payload_bytes=size,
                                                              allocation_bytes=size + len(GUARD))
                                                        for (owner, slot), size in sorted(capacities.items())],
                   weight_payload_bytes=sum(w.view.size for w in weights) + additional_bytes,
                   calls=[plan_counts(cmds) for cmds in calls],
                   images=[dict(pd=owner, symbol=symbol, sha256=images[symbol][0]["sha256"],
                                payload_bytes=images[symbol][0]["payload_bytes"], pc=images[symbol][0]["pc"],
                                argument_kinds=k.kinds, clusters=k.cluster_count, cores=k.core_count,
                                elf_sha256=images[symbol][0].get("elf_sha256"))
                           for (owner, symbol), k in sorted(kernels.items())])
    if getattr(args, "sharded_output", False):
        planned["output_shards"] = [[vars(v) for v in parts] for parts in args._output_parts]
    if getattr(args, 'mac14', None):
        engines = mac14_pipe.engines() if args.mac14_pipe else mac14.engines()
        if args.mac14_fold:
            engines.update(mac14_fold.engines())
        planned["resident_engines"] = {name: engines.get(name, "cl") for _, name in kernels}
    if getattr(args, "paired_images", None):
        planned["paired"] = args._paired_plan.summary()
        routing = stream16.engines() if getattr(args, "stream16", False) else {
            symbol: engine for symbol, engine, _ in paired_images15.IMAGES.values()
        }
        if getattr(args, "row_profile17", None):
            routing.update(row_engine.engines())
            planned["row_policy17"] = args._row_policy17.report()
            planned["multi17_shapes"] = sorted({cmd.arguments[5:] for call in calls for cmd in call
                                                if isinstance(cmd, Launch) and cmd.kernel == row_engine.PRODUCT})
        if getattr(args, "graph20_mode", None):
            routing.update(graph20_options.engines(planned["paired"]["graph20"]["providers"]))
            native_allocations = [sum(size + len(GUARD) for (owner, _), size in capacities.items() if owner == pd)
                                  for pd in (0, 1)]
            native_images = [sum((len(images[symbol][1])+63)//64*64 for owner, symbol in kernels if owner == pd)
                             for pd in (0, 1)]
            resident_bytes = [data + code for data, code in zip(native_allocations, native_images, strict=True)]
            graph20_options.policy.fit(resident_bytes)
            planned["graph20"] = dict(planned["paired"]["graph20"], policy=graph20_options.policy.report(),
                                      allocated_bytes_by_pd=native_allocations, image_bytes_by_pd=native_images,
                                      resident_bytes_by_pd=resident_bytes,
                                      budget_basis="logical guarded native allocations plus resident image registration")
            if panel_gather is not None:
                planned["graph20"]["panel_gather"] = panel_gather
            if graph20_options.policy21 is not None:
                graph20_options.policy21.fit(resident_bytes)
                planned["graph21"] = dict(policy=graph20_options.policy21.report(),
                                          providers=planned["paired"]["graph20"]["graph21_providers"],
                                          split_scratch_bytes_by_pd=planned["paired"]["graph20"]["graph21_split_scratch_bytes_by_pd"],
                                          resident_bytes_by_pd=resident_bytes,
                                          budget_basis=planned["graph20"]["budget_basis"])
        planned["resident_engines"] = {name: routing.get(name, "cl") for _, name in kernels}
        planned["numerical_contract"] = "K32 Q8 weights, paired A8 per K slice, ordered FP32 slice reductions"
        if getattr(args, "multi17_variant", "paired") == "three":
            planned["numerical_contract"] = "K32 Q8 weights, three-digit A8 prefill tiles and paired A8 singles"
        if getattr(args, "exact17_images", None):
            planned["numerical_contract"] = "K32 Q8 weights, ordered FP32 prefill and paired A8 decode"
        if getattr(args, "shared_projection_weights", False):
            planned["weight_layout"] = "shared-stream16-k32-n32"
        if getattr(args, "graph20_mode", None):
            planned["numerical_contract"] = "K32 Q8 weights, ordered three-digit prefill and two-digit single rows"
    return planned, images, kernels, capacities, guards, weights, reference, steps, blocks, subset, calls, packing, mixed_b


def verify_model(file):
    before = os.fstat(file.fileno())
    a.require(a.file_hash(file) == a.WEIGHTS, "real weight identity mismatch")
    verify_weight_identity(file, before)
    return before


def verify_weight_identity(file, before):
    now = os.fstat(file.fileno())
    a.require((now.st_ino, now.st_size, now.st_mtime_ns, now.st_ctime_ns) ==
              (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns),
              "weight file changed while preparing or uploading")


def finish_model_run(native, model, journal, completion, failure):
    """Attempt owner close even if teardown diagnostics or file cleanup fail."""
    first = failure

    def preserve(error):
        nonlocal first
        if first is None:
            first = error

    def record(event, error=None, **fields):
        try:
            if error is not None:
                fields.update(error=type(error).__name__, message=str(error))
            journal.add(event, **fields)
        except BaseException as logging_error:
            preserve(logging_error)

    def report(phase):
        try:
            return native.report()
        except BaseException as error:
            preserve(error)
            record("close_report_error", error, phase=phase)
            return None

    before = report("before") if native is not None and native.session else None
    if failure is not None:
        record("workload_error", failure, **({"provider": before} if before is not None else {}))
    if model is not None:
        try:
            model.close()
        except BaseException as error:
            preserve(error)
            record("model_close_error", error)
    if native is not None and native.session:
        try:
            status = native.close()
        except BaseException as error:
            preserve(error)
            record("close_error", error, retained=bool(native.session), external_recovery_required=bool(native.session))
        else:
            retained = bool(native.session)
            if status != 0 or retained:
                preserve(RuntimeError(f"native owner retirement failed (status={status}, retained={retained})"))
            after = report("after") if retained else None
            record("close", status=status, retained=retained, before=before, after=after,
                   external_recovery_required=retained)
    if first is None and completion is not None:
        event, provider = completion
        record(event, provider=provider)
    try:
        journal.file.close()
    except BaseException as error:
        preserve(error)
    if failure is None and first is not None:
        raise first


def operate(args):
    planned, images, kernels, caps, guards, weights, reference, steps, blocks, subset, calls, packing, mixed_b = prepare(args)
    if args.preflight:
        print(json.dumps(planned, indent=2, sort_keys=True))
        return
    a.require(args.grant is not None and args.native is not None and args.native_sha256 is not None and args.out is not None,
              "native execution requires --grant, --native, --native-sha256 and --out")
    with args.native.open("rb") as library:
        a.require(a.file_hash(library) == args.native_sha256, "native provider identity mismatch")
    grants, grant_hash = parse_grants(args.grant, {pd for pd, _ in caps})
    journal = Ledger(args.out)
    has_weights = bool(weights or getattr(args, "paired_images", None) or args.projection)
    cpu_work = ["independent validation"]
    if has_weights:
        cpu_work.append("weight file streaming")
    if args.stage != "component":
        cpu_work.append("RoPE coefficients")
    if args.stage in ("model", "mixed"):
        cpu_work.append("greedy selection")
    if args.projection:
        cpu_work.append("fixture activation from embeddings and RMS scale")
    if packing:
        cpu_work.append("explicit Q8_0 to S4 K32 conversion" if getattr(args, "s4_study", None) else "one-time Q8_0 block decode to INT8 planes" if args.matrix_terms else "one-time byte-preserving weight layout conversion")
    if args.tile_output:
        cpu_work.append("tile-major logits reassembly on multirow reads")
    model = None
    native = None
    failure = None
    completion = None
    try:
        journal.add("prepared", **planned, grant_sha256=grant_hash, grants=grants, native_sha256=args.native_sha256,
                    host=dict(node=platform.node(), system=platform.system(), kernel=platform.release(),
                              architecture=platform.machine(), python=platform.python_version(), pid=os.getpid()),
                    cpu_work=cpu_work, pack_codec_sha256=args.pack_pin,
                    cpu_operator_fallback=False, inter_domain_route="explicit_host_staging")
        if has_weights:
            model = args.weights.open("rb")
            identity = verify_model(model)
            journal.add("weights_verified", size=identity.st_size)
        if args.projection:
            fixtures, expected = workers.fixture_data(args.assets, model, args.projection, reference, subset)
            verify_weight_identity(model, identity)
            subset = subset[0], subset[1], fixtures, subset[3], subset[4], expected
        engines = planned.get("resident_engines", {})
        options = dict(sdnn=True, mixed=True) if (getattr(args, 'mac14', None) or getattr(args, 'paired_images', None)) else {}
        native = Native(args.native, replay=args.replay, overlap=args.overlap, **options)
        if getattr(args, "mac14_profile", None):
            verify_xdnn_mapping(args.xdnn_sha256)
            journal.add("calibration_verified", xdnn_sha256=args.xdnn_sha256)
        if getattr(args, "graph21", None):
            from compiler.v04.policy21 import XRE, check_target

            check_target(grants, args.native_sha256, Path("/sys"))
            verify_xdnn_mapping(XRE, "libxpurt.so")
        elif getattr(args, "row_profile17", None):
            from compiler.v04.row_policy17 import XRE, check_target
            check_target(grants, args.native_sha256, Path("/sys"))
            verify_xdnn_mapping(XRE, "libxpurt.so")
        journal.add("open_begin")
        native.open(grants)
        journal.add("opened", provider=native.report())
        for (owner, slot), size in sorted(caps.items()):
            native.allocate(owner, slot, size + len(GUARD))
        for view in guards:
            native.upload(view, GUARD)
        journal.add("allocated", provider=native.report())
        baseline = native.report()
        for (owner, symbol), kernel in sorted(kernels.items()):
            journal.add("bind_begin", pd=owner, symbol=symbol)
            if engines.get(symbol) == "sdnn":
                native.bind(owner, kernel, *images[symbol], engine="sdnn")
            else:
                native.bind(owner, kernel, *images[symbol])
        post_bind = native.report()
        padded_image_bytes = sum((len(images[symbol][1]) + 63) // 64 * 64 for _, symbol in kernels)
        delta = counter_delta(baseline, post_bind)
        journal.add("images_bound", provider=post_bind, counters=delta)
        expected_code=0 if getattr(args,"reload_index",0) else padded_image_bytes
        a.require(delta["bindings"] == len(kernels) and delta["code_h2d_bytes"] == delta["code_d2h_bytes"] == expected_code,
                  "native image registration/readback coverage mismatch")
        prepared_at = perf_counter_ns()
        sequences = (tuple(segment[0] for batches in blocks for segment in batches) if args.replay else calls)
        for commands in sequences:
            native.prevalidate(commands)
        journal.add("physical_launch_views_validated", unique_launches=len(native.launches),
                    replay=args.replay, prepare_ns=perf_counter_ns()-prepared_at,
                    overlap=[native.graph_overlap_counts(seq) for seq in sequences] if args.overlap else [])
        if weights or getattr(args, "paired_images", None):
            journal.add("weights_upload_begin", expected_payload_bytes=planned["weight_payload_bytes"] + planned.get("paired", {}).get("uploaded_bytes", 0))
            validate_panel = None
            if args.simd_v2:
                from compiler.v04.q8_simd_v2 import validate_panel_scales

                validate_panel = validate_panel_scales
            encode = None
            if args.lane_weights:
                from compiler.v04.q8_lanes import Projection
                encode = Projection(args.lane_weights).pack
                validate_panel = None  # checked by encode before changing layout
            if getattr(args, "s4_study", None):
                from compiler.v04.block15 import requantize_q8_0
                encode = lambda data, shape: requantize_q8_0(data, wide=args.s4_study == "widened")
            codec = None
            if args.pack_pin:
                from .weight_codec import Codec
                codec = {False:Codec(args.native.parent/"libpack.so",args.pack_pin,args.lane_weights)}
                if args.secondary:
                    codec[True] = Codec(args.native.parent/"libpack.so",args.pack_pin,"narrow_il")
            if args.matrix_terms:
                from .matrix_codec import MatrixCodec, workspaces
                for view in sorted(workspaces(calls),key=lambda v:(v.owner,v.allocation,v.offset)):
                    native.upload(view,bytes(view.size))
                if args.stacked_terms:
                    from compiler.v04 import stacked
                    stacked.initialize(native,calls)
                    if getattr(args, "mac14_fold", None):
                        from compiler.v04 import mac14_fold
                        mac14_fold.initialize(native, calls)
                journal.add("matrix_initialized",provider=native.report())
                post_bind=native.report()
                compact=[p.destination for p in packing if args.rect and
                         p.destination.size==2*(p.shape.outputs*p.shape.inputs+64)]
                codec={False:MatrixCodec(native,args.matrix_terms,planned.get("chunks",()),compact)}
            upload_weights(native, model, weights, packing, validate_panel, encode, codec)
            extra_upload = 0
            if getattr(args, "paired_images", None):
                extra_upload = args._paired_plan.upload(native, model)
                a.require(extra_upload == planned["paired"]["uploaded_bytes"], "paired arena accounting")
            verify_weight_identity(model, identity)
            loaded = native.report()
            journal.add("weights_uploaded", counters=counter_delta(post_bind, loaded), provider=loaded)
            a.require(loaded["h2d_bytes"] - post_bind["h2d_bytes"] == planned["weight_payload_bytes"] + extra_upload,
                      "weight transfer does not cover every recorded span")
        check_guards(native, guards, journal)
        if args.stage == "component":
            run_component(native, subset, journal, args.repeat, bool(args.projection))
        elif args.stage == "layer":
            run_layer(native, subset, reference, args.reference, journal, args.repeat, args.trace_ops)
        elif args.stage == "mixed":
            run_mixed(native, subset, blocks, reference, mixed_b, args, journal)
        else:
            if args.matrix_probe:
                args.audit_weights=weights
                args.audit_model=model
            run_model(native, steps, blocks, reference, args, journal)
            if getattr(args, "paired_images", None):
                args._paired_plan.check_guards(native)
        check_guards(native, guards, journal)
        if args.resident:
            import time,resource
            journal.add("process_stats",cpu_time_ns=time.process_time_ns(),
                        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        event = ("s4_capture_complete" if getattr(args, "s4_study", None) else
                 "paired_capture_complete" if getattr(args, "paired_images", None) and args.fixed_input else "workload_pass")
        completion = event, native.report()
    except BaseException as error:
        failure = error
        raise
    finally:
        finish_model_run(native, model, journal, completion, failure)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="the immutable v0.3 evidence directory")
    parser.add_argument("--stage", choices=("component", "layer", "model", "mixed"), required=True)
    parser.add_argument("--profile", choices=(*a.PLANS, "single-last"), default="single")
    parser.add_argument("--on-pd", choices=(0, 1), type=int, default=0, help="owner for the component or first-layer stage")
    parser.add_argument("--model-pd", choices=(0, 1), type=int,
                        help="relocate the entire single-owner raw model to a selected granted domain")
    parser.add_argument("--barrier-dir", type=Path, help="private coordinator barrier for matched data-parallel requests")
    parser.add_argument("--barrier-timeout", type=float, default=900)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--reference-b", type=Path, help="independent original-weights FP64 oracle for mixed request B")
    parser.add_argument("--reference-b-sha256", help="optional independently recorded digest for B's run.json")
    parser.add_argument("--native", type=Path)
    parser.add_argument("--native-sha256")
    parser.add_argument("--grant", type=Path)
    parser.add_argument("--out", type=Path, help="new directory for raw outputs and a durable event journal")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--steps", type=int, default=6, help="number of archived sequential calls in the model stage")
    parser.add_argument("--mixed-calls", type=int, choices=range(4, 9), default=8,
                        help="mixed schedule starts batching on call 4 and reuses the released B slot on call 8")
    parser.add_argument("--tile-output", type=int, metavar="COLUMNS",
                        help="limit channels per terminal projection launch; tile layout is materialized after device readback")
    parser.add_argument("--capture-layers", action="store_true", help="diagnostic model mode with a wait and download after every layer")
    parser.add_argument("--trace-waves",action="store_true",help="trace unchanged dependency waves and transfers")
    parser.add_argument("--trace-ops", action="store_true",
                        help="diagnostic mode with independent submit, wait and counters for each operation")
    parser.add_argument("--panel", choices=("off", "prefill", "decode", "both"), default="off",
                        help="explicitly select the independently pinned Q8_0 panel candidate")
    parser.add_argument("--force-single",action="store_true",help="disable logical card placement for a control run")
    parser.add_argument("--shared-scales",action="store_true")
    parser.add_argument("--min-peer-bytes",type=int,default=0)
    parser.add_argument("--fanout", choices=("serial", "parallel", "fuse","tile"))
    parser.add_argument("--secondary",type=Path)
    parser.add_argument("--secondary-pin")
    parser.add_argument("--pack-pin", help="pinned library for direct Q8_0 constant packing")
    parser.add_argument("--lane-weights", nargs="?", const="lane", choices=("lane","narrow","interleave","bfcode","bf_il","narrow_il"), help="use independently reviewed output-vector Q8 images")
    parser.add_argument("--simd-v2", type=Path, metavar="REVIEW_DIRECTORY",
                        help="use independently reviewed, resident row-major activation SIMD v2 projections")
    parser.add_argument("--simd-v2-review-sha", help="independent SHA-256 pin for the SIMD v2 review.json")
    parser.add_argument("--simd-max-terms", type=int, help="maximum N 脳 K 脳 T multiply terms per SIMD launch")
    parser.add_argument("--workers", choices=("standard", "full"), default="standard",
                        help="select independently pinned raw Q8_0 projections with 64 logical workers")
    parser.add_argument("--projection", choices=("prefill", "decode"),
                        help="use a real 2048 by 2048 checkpoint projection with actual token embeddings in the component stage")
    parser.add_argument("--preflight", action="store_true", help="read only archive pins and print the prepared plan")
    parser.add_argument("--matrix-policy",choices=("base","split","coalesce"),default="base")
    parser.add_argument("--matrix-images",type=Path)
    parser.add_argument("--alternate",action="store_true")
    parser.add_argument("--aux-images",type=Path)
    parser.add_argument("--tiled-score",action="store_true")
    parser.add_argument("--row-gate",choices=["scalar","vector"])
    parser.add_argument("--row-norm",choices=["scalar","vector"])
    parser.add_argument("--wide-terms",type=int,choices=(6,9))
    parser.add_argument("--stack-chunks",action="store_true")
    parser.add_argument("--stacked-terms",type=int,choices=(6,9))
    parser.add_argument("--fold-k",type=int)
    parser.add_argument("--matrix-probe",action="store_true")
    parser.add_argument("--matrix-terms",type=int,choices=[1,3,4,6])
    parser.add_argument("--matrix-long",action="store_true")
    parser.add_argument("--no-reuse",action="store_true")
    parser.add_argument("--matrix-limit",type=float,default=.01)
    parser.add_argument("--fixed-input",action="store_true")
    parser.add_argument("--schedule", choices=("one","parallel","striped","cost-aware","siblings","expansion"), help="benchmark a specific feasible card plan")
    parser.add_argument("--vec", choices=("simd",), help="explicit vector activation encoding")
    parser.add_argument("--paired-all", action="store_true", help="also pair narrow and terminal single-row projections")
    parser.add_argument("--paired-images", type=Path, help="enable reviewed resident K-sliced SDNN projections")
    parser.add_argument("--stream16", action="store_true",
                        help="fuse paired K32 slices in the reviewed stream16 image catalog")
    parser.add_argument("--shared-projection-weights", action="store_true",
                        help="reuse the resident Stream16 projection weights across prefill and decode")
    parser.add_argument("--multi17-images", type=Path, help="reviewed multiple-row Stream16 image catalog")
    parser.add_argument("--multi17-variant", choices=("paired", "three"), default="paired",
                        help="activation digits used by each native multi-row tile")
    parser.add_argument("--row-profile17", type=Path, help="explicit measured row-tiling policy")
    parser.add_argument("--exact17-images", type=Path, help="reviewed ordered FP32 prefill over the shared Stream16 weights")
    parser.add_argument("--graph20-mode", choices=("control", "m28", "m1", "both", "auto"),
                        help="select a reviewed shared-weights projection arm")
    parser.add_argument("--graph20-images", type=Path, help="reviewed W20 catalogs under m28 and m1")
    parser.add_argument("--graph20-fast-pack", action="store_true",
                        help="use the reviewed exact single-row encoder from graph20-images/encode")
    parser.add_argument("--graph21", choices=("compact", "split", "both", "auto"),
                        help="use a reviewed compact M28 or split SIMD encoding route")
    parser.add_argument("--graph20-panel-gather", type=Path,
                        help="reviewed strided-copy catalog for contiguous narrow panel results")
    parser.add_argument("--graph20-budget", type=int, nargs=2, metavar=("BYTES_PD0", "BYTES_PD1"),
                        help="limit resident data allocation on each domain")
    parser.add_argument("--stream16-reuse", action="store_true",
                        help="reuse the stream16 encoding for consecutive projections of the same local input")
    parser.add_argument("--s4-study", choices=("packed", "widened"),
                        help="explicit Q8 to S4 fixed-trajectory comparison, requires paired output verification")
    parser.add_argument("--sharded-output", action="store_true", help="materialize proven terminal slices directly from their owners")
    parser.add_argument("--fast16-rect-mac", action="store_true", help="native products on admitted rectangular panels")
    parser.add_argument("--mac14-fold", type=Path, help="compute the matching depth partitions of three-fold products")
    parser.add_argument("--mac14-dual", type=Path, help="issue the two-tile product on paired DMA ports")
    parser.add_argument("--mac14-profile", type=Path, help="per-domain measured hot timings for admitted SDNN versus XDNN")
    parser.add_argument("--xdnn-sha256", help="XDNN identity verified by the operator for the timing profile")
    parser.add_argument("--mac14-batch", type=Path, help="enable two-tile issue for aligned eight-role products")
    parser.add_argument("--mac14-pipe", type=Path, help="substitute verified eight-role short products when eligible")
    parser.add_argument("--mac14", type=Path, help="use verified mixed-engine three-row products from this dual build")
    parser.add_argument("--join-rows", action="store_true", help="combine three unit-scale activation panels into one 96-row product")
    parser.add_argument("--merge", action="store_true", help="fuse independent same-input projections")
    parser.add_argument("--rect", choices=("all","wide","deep","body","extreme"), help="explicit three-activation, two-weight precision contract")
    parser.add_argument("--overlap",action="store_true",help="split host transfers across independent work")
    parser.add_argument("--full-depth", action="store_true", help="keep the full reduction dimension on one SDK row")
    parser.add_argument("--replay", action="store_true", help="prepare and replay native host command sequences")
    parser.add_argument("--resident",action="store_true")
    parser.add_argument("--reloads",type=int,default=1)
    args = parser.parse_args()
    if args.force_single and (args.fanout or args.matrix_policy!="base" or not args.matrix_terms):
        parser.error("force-single requires an unpartitioned matrix graph")
    args.auto_card=bool(args.stacked_terms and args.wide_terms and not args.force_single
                        and args.fanout is None and args.matrix_policy=="base"
                        and not args.matrix_probe and not args.trace_waves)
    if not 1<=args.reloads<=16 or (args.reloads>1 and not args.resident):
        parser.error("reload requires bounded resident ownership")
    if bool(args.aux_images)!=bool(args.row_gate or args.row_norm or args.tiled_score) or (args.aux_images and
            (args.profile!="single-last" or args.stage!="model" or (args.capture_layers and not args.matrix_terms))):
        parser.error("row plans require an explicitly reviewed native catalog and linear model plan")
    if args.alternate and (args.stage!="model" or args.profile!="single-last" or args.steps>len(ALT_CALLS)):
        parser.error("alternate history requires the matching model schedule")
    if args.shared_scales and (args.fanout!="parallel" or args.matrix_terms!=6 or args.matrix_policy=="coalesce"):
        parser.error("shared scales require parallel three-plane projections without coalescing")
    if args.min_peer_bytes and (args.min_peer_bytes<0 or not args.fanout
                                or not (args.matrix_terms or args.graph20_panel_gather)):
        parser.error("peer cutoff requires multi-domain matrix execution")
    if args.schedule=="expansion" and not args.join_rows:
        parser.error("expansion placement requires joined row planning")
    if args.join_rows and not args.wide_terms:
        parser.error("joining rows requires wide products")
    if (args.wide_terms or args.stack_chunks) and not args.stacked_terms:
        parser.error("additional plane layouts require stacking")
    if args.stacked_terms and (args.matrix_terms!=6 or args.fold_k or args.matrix_probe):
        parser.error("stacking requires three planes and no other product rewrite")
    if args.fold_k is not None and (not args.fold_k or args.matrix_terms!=6):
        parser.error("K folding requires six terms")
    if args.matrix_probe and (args.matrix_terms not in (4,6) or not args.fixed_input or args.trace_ops
                              or args.trace_waves or args.capture_layers or args.matrix_policy!="base"):
        parser.error("matrix boundary audit requires isolated fixed inputs")
    if args.matrix_terms:
        if not (args.matrix_images and args.profile=="single-last" and args.stage=="model" and
                args.lane_weights=="interleave" and not ((args.trace_ops and args.capture_layers) or
                args.secondary or args.pack_pin or args.barrier_dir) and args.fanout in (None,"parallel","serial") and
                0<args.matrix_limit<=.01 and args.resident):
            parser.error("unsupported matrix experiment")
    elif (args.fixed_input and not (args.s4_study or args.paired_images)) or args.no_reuse or args.matrix_long or args.matrix_images:
        parser.error("select a matrix contract explicitly")
    if args.resident:
        os.environ["K2RT_V04_RESIDENT_IMAGES"]="1"
        os.environ["K2RT_V04_RESIDENT_TRACE"]="1"
    if not 1 <= args.repeat <= 100 or not 1 <= args.steps <= len(a.CALL_HASHES):
        parser.error("repeat or step count outside the supported range")
    if args.sharded_output and not (args.auto_card and args.matrix_terms and args.replay
                                    and not (args.capture_layers or args.matrix_probe or args.overlap)):
        parser.error("--sharded-output requires automatic matrix replay with terminal outputs")
    if args.paired_all and not args.paired_images:
        parser.error("--paired-all requires a reviewed paired image catalog")
    if args.stream16 and not args.paired_images:
        parser.error("--stream16 requires --paired-images with the stream16 image catalog")
    if args.shared_projection_weights and not (args.stream16 and args.paired_all):
        parser.error("--shared-projection-weights requires --stream16 and --paired-all")
    if (args.row_profile17 or args.multi17_images) and not (
            args.shared_projection_weights and args.row_profile17 and args.multi17_images):
        parser.error("multi-row lowering requires both --row-profile17 and --multi17-images with shared weights")
    if args.multi17_variant == "three" and not args.row_profile17:
        parser.error("three-digit multi-row lowering requires an explicit row policy")
    if args.exact17_images and (not args.shared_projection_weights or args.row_profile17):
        parser.error("ordered prefill requires shared weights and its own image catalog")
    if args.graph20_mode:
        from compiler.v04.graph20 import PD_CAPACITY

        if not (args.shared_projection_weights and args.multi17_variant == "three" and args.row_profile17):
            parser.error("W20 requires the reviewed W17 three-digit shared projection graph")
        if (args.graph20_mode != "control" or args.graph20_fast_pack) and not args.graph20_images:
            parser.error("W20 candidate arms require the reviewed image directory")
        if args.graph20_budget is None:
            args.graph20_budget = (PD_CAPACITY, PD_CAPACITY)
        if any(not 0 < item <= PD_CAPACITY for item in args.graph20_budget):
            parser.error("W20 budget exceeds KL1 domain capacity")
    elif args.graph20_images or args.graph20_budget or args.graph20_panel_gather or args.graph20_fast_pack:
        parser.error("W20 images, fast pack, gather and budget require an explicit projection arm")
    if args.graph21 and not (args.graph20_mode == "auto" and args.graph20_fast_pack):
        parser.error("W21 requires --graph20-mode auto and --graph20-fast-pack")
    if args.stream16_reuse and not args.stream16:
        parser.error("--stream16-reuse requires --stream16")
    if args.paired_images and not (
            args.stage == "model" and args.profile == "single-last" and args.lane_weights == "interleave"
            and args.fanout == "fuse" and args.replay and args.resident and args.reloads == 1
            and (not args.alternate or args.shared_projection_weights)
            and not any((args.secondary, args.s4_study, args.matrix_terms, args.capture_layers, args.pack_pin,
                         args.model_pd is not None, args.overlap, args.tile_output, args.projection))):
        parser.error("paired projections require single-last Q8 interleave with resident fused replay")
    if args.s4_study and not (args.stage == "model" and args.profile == "single-last" and args.fixed_input
                              and args.lane_weights == "interleave" and args.fanout in ("fuse", "tile")
                              and args.replay and args.resident and not any((args.secondary, args.pack_pin,
                                                                          args.matrix_terms, args.capture_layers))):
        parser.error("S4 comparison requires fixed-input resident replay with fused or tiled placement")
    if args.mac14_fold and not args.mac14:
        parser.error("--mac14-fold requires --mac14")
    if args.mac14_profile and not (args.mac14_pipe and args.xdnn_sha256 and len(args.xdnn_sha256) == 64
                                   and all(c in "0123456789abcdef" for c in args.xdnn_sha256)):
        parser.error("--mac14-profile requires the verified XDNN SHA-256 and --mac14-pipe")
    if args.mac14_dual and not args.mac14_batch:
        parser.error("--mac14-dual requires --mac14-batch")
    if args.mac14_batch and not args.mac14_pipe:
        parser.error("--mac14-batch requires --mac14-pipe")
    if args.mac14_pipe and not args.mac14:
        parser.error("--mac14-pipe requires --mac14")
    if args.fast16_rect_mac and not (args.mac14 and args.mac14_dual and args.rect == "extreme"):
        parser.error("--fast16-rect-mac requires extreme rectangular placement with dual MAC")
    if args.mac14 and not (args.auto_card and args.matrix_terms and args.replay and args.resident
                           and not (args.matrix_probe or args.overlap or args.capture_layers or (args.rect and args.rect != "extreme") or args.fold_k)):
        parser.error("--mac14 requires resident automatic card matrix replay without probes or secondary transformations")
    if (args.merge or args.schedule or args.vec) and not args.auto_card:
        parser.error("requested lowering requires card planning")
    if args.overlap and (not args.replay or args.capture_layers):
        parser.error("overlap requires unsegmented native replay")
    if args.rect and not (args.auto_card and args.stacked_terms==args.wide_terms==9):
        parser.error("rectangular lowering requires the nine-product parent schedule")
    if args.full_depth and not args.auto_card:
        parser.error("full depth requires automatic card planning")
    if args.replay and (args.stage != "model" or args.trace_ops or args.trace_waves or args.matrix_probe):
        parser.error("replay needs complete model command segments without command tracing")
    if args.capture_layers and args.stage not in ("model", "mixed"):
        parser.error("--capture-layers requires the model or mixed stage")
    if args.trace_ops and args.stage == "component":
        parser.error("the component stage already measures one submission and wait")
    if args.tile_output is not None and (args.stage not in ("model", "mixed") or args.tile_output < 16 or args.tile_output % 16):
        parser.error("--tile-output requires the model or mixed stage and a positive multiple of 16")
    if (args.stage == "component" and args.panel == "both") or (args.stage == "layer" and args.panel not in ("off", "prefill")):
        parser.error("use one prefill or decode component, or a prefill layer")
    if args.projection and (args.stage != "component" or args.panel != "off"):
        parser.error("--projection requires the raw component stage")
    if args.stage == "component" and args.workers == "full" and not args.projection:
        parser.error("--workers full requires a raw projection component or a layer/model stage")
    if args.model_pd is not None and (args.stage != "model" or args.profile not in ("single", "single-last") or args.panel != "off"):
        parser.error("--model-pd requires a raw single-owner model profile")
    if args.barrier_dir and (args.model_pd is None or args.capture_layers or args.trace_ops or
                             not 0 < args.barrier_timeout < 86400):
        parser.error("--barrier-dir requires --model-pd and tail-wait timing")
    if args.stage == "mixed":
        if args.profile != "graph" or args.panel != "off":
            parser.error("the archived mixed schedule requires --profile graph and raw Q8_0 projections")
        if args.tile_output is None and not args.simd_v2:
            args.tile_output = 4096
    if args.simd_v2:
        if (not args.simd_v2_review_sha or not args.simd_max_terms or args.simd_max_terms < 1 or
                args.stage == "component" or args.panel != "off" or args.tile_output is not None):
            parser.error("SIMD v2 requires reviewed images and a positive launch budget on a layer, model or mixed stage")
    elif args.simd_v2_review_sha is not None or args.simd_max_terms is not None or args.lane_weights:
        parser.error("SIMD review and launch budget require --simd-v2")
    if bool(args.secondary)!=bool(args.secondary_pin) or (args.secondary and
            (args.fanout!="tile" or args.lane_weights!="interleave" or not args.pack_pin)):
        parser.error("tiled scheduling requires pinned compact layouts and one-pass packing")
    if args.trace_waves and (not args.fanout or args.trace_ops):
        parser.error("dependency timeline requires unfenced parallel plan")
    if args.pack_pin and not args.lane_weights:
        parser.error("column packer needs a reviewed encoding profile")
    if args.lane_weights in ("bfcode","bf_il") and not args.fanout:
        parser.error("expanded code requires partitioned immutable arenas")
    if args.fanout and (not args.simd_v2 or args.profile != "single-last" or args.stage != "model" or
                        (args.capture_layers and not args.matrix_terms) or args.model_pd is not None or args.barrier_dir):
        parser.error("fanout requires a single source-owner SIMD model plan without capture")
    original_dir=args.out
    for epoch in range(1 if args.preflight else args.reloads):
        args.reload_index=epoch
        if args.reloads>1 and not args.preflight:
            args.out=original_dir.with_name(original_dir.name+f"-{epoch:02d}")
        operate(args)


if __name__ == "__main__":
    main()
