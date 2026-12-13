#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Use repeated resident request waves to measure a cold/warm placement crossover."""

from argparse import ArgumentParser
from collections import Counter
import json
import math
from pathlib import Path
import time
import types

import torch

from crossover17 import CALIBRATION_WAVES, FAILED_TRANSACTION, HOLDOUT_WAVES, ORDER, admit, bind, calibrate
from routes import digest, require
from run_graph import LICENSE, MODULE, check, fixture, save, write_data
from run_joint17 import ReplicaQueue, TorchLane
from run_workloads17 import prepare
from verify_crossover17 import verify
from verify_workloads17 import audit_stats


HOLDOUT_WORDS = ("Morning Night Family Long Small Bright River Sky Cloud Star Tree Bird City Road House Door Window "
                 "Sun Moon Music Ocean Mountain Food Coffee Animal Model Team Number Game Friend Color Rain")
HOLDOUT_IDS = (84344, 50437, 15192, 6583, 25307, 74676, 85699, 45948, 16055, 12699, 6533, 65270, 12730,
               56959, 28607, 52260, 4267, 30092, 76019, 24128, 96183, 91169, 26746, 82280, 41415, 1712,
               14597, 2833, 4868, 41637, 1636, 59039)


def independent_inputs(args, original):
    path = args.upstream/"feed_forward.py"
    check(path, MODULE)
    check(args.upstream/"LICENSE", LICENSE)
    source = types.ModuleType("torchtune_feed_forward")
    exec(compile(path.read_bytes(), str(path), "exec"), source.__dict__)
    # Use the historical pinned fixture's one-token attention construction with
    # distinct vocabulary entries. The original module globals stay intact.
    bind = types.FunctionType(fixture.__code__, dict(fixture.__globals__, TOKENS=list(HOLDOUT_IDS),
                                                     PROMPTS=HOLDOUT_WORDS))
    report = {}
    x, _ = bind(args.model/"model.safetensors", report, source)
    require(report["model_sha256"] == original["model_sha256"] and report["weights"] == original["weights"]
            and not set(report["ids"]) & set(original["ids"]), "resident holdout model or token custody")
    return x


def numerics(value, reference, folder, location, diagnostic):
    expected = reference.double()
    actual = value.double()
    error = (actual-expected).abs()
    ratios = error/(1e-4+1e-4*expected.abs())
    ratio = float(ratios.max())
    raw = bytes(value.contiguous().view(torch.uint8).flatten().tolist())
    pin = digest(raw)
    target = folder/f"{pin}.f32"
    if not target.exists():
        with target.open("xb") as file:
            file.write(raw)
    if not 0 <= ratio <= 1:
        worst = int(torch.where(torch.isfinite(ratios), ratios, float("inf")).flatten().argmax())
        def figure(tensor):
            number = float(tensor.flatten()[worst])
            return number if math.isfinite(number) else str(number)
        failure = dict(location, output_sha256=pin, word=worst, column=worst%value.shape[1],
                       row=worst//value.shape[1], observed=figure(actual), expected=figure(expected),
                       absolute_error=figure(error), normalized_error=figure(ratios),
                       failing_words=int(((ratios > 1) | ~torch.isfinite(ratios)).sum()))
        if not diagnostic:
            save(folder.parent/"fp32-failure.json", failure)
            raise ValueError("crossover FP32 tolerance")
        with (folder.parent/"fp32-failures.jsonl").open("a", encoding="ascii", newline="\n") as stream:
            stream.write(json.dumps(failure, allow_nan=False, sort_keys=True)+"\n")
        return dict(output=pin, max_abs=float(error.max()) if torch.isfinite(error).all() else "nonfinite",
                    max_normalized_error=ratio if math.isfinite(ratio) else "nonfinite", rejected=failure)
    return dict(output=pin, max_abs=float(error.max()), max_normalized_error=ratio)


def session(api, ir, plan, weights, key, placement, samples, refs, waves, blobs, context, diagnostic):
    domains = (0, 1) if placement == "replicas" else (0,)
    owners, captured = {}, []

    def create(pd):
        lane = TorchLane(api, ir, plan, weights, key, f"pd{pd}")
        owners[pd] = lane
        return lane

    begin = time.monotonic_ns()
    queue = ReplicaQueue(domains, create)
    try:
        loaded = queue.stats()
        require(len({stats["pd"][pd]["pid"] for stats, pd in zip(loaded, domains, strict=True)}) == len(domains),
                "distinct resident workers")
        warm = []
        for pd, state in zip(domains, loaded, strict=True):
            audit_stats(state, state, key, f"pd{pd}", 0)
            output = []
            queue.call(pd, "run", samples[pd], output)
            warm.append((pd, output))
        ready = time.monotonic_ns()
        counts = Counter()
        last = ready
        for i in range(waves):
            ordering = [(j+i) % len(samples) for j in range(len(samples))]
            output = [[] for _ in ordering]
            batch = queue.run(((samples[j], box) for j, box in zip(ordering, output, strict=True)))
            require(last <= batch["begin_ns"] < batch["end_ns"] and
                    [row["index"] for row in batch["requests"]] == list(range(len(samples))), "resident wave order")
            last = batch["end_ns"]
            per = Counter(row["pd"] for row in batch["requests"])
            require(set(per) == set(domains), "resident dynamic lane use")
            counts.update(per)
            captured.append((batch, ordering, output))
        after = queue.stats()
    finally:
        queue.close()
        done = time.monotonic_ns()
    require(not queue.owners and not queue.quarantined, "resident crossover owner drain")
    retired = [owners[pd].retired for pd in domains]
    for index, pd in enumerate(domains):
        audit_stats(after[index], loaded[index], key, f"pd{pd}", counts[pd]+1)
        audit_stats(retired[index], loaded[index], key, f"pd{pd}", counts[pd]+1, True)
    result = []
    for wave, (batch, ordering, outputs) in enumerate(captured):
        for row, sample, (value,) in zip(batch["requests"], ordering, outputs, strict=True):
            row["sample"] = sample
            row.update(numerics(value, refs[sample], blobs, dict(context, route=placement, waves=waves, wave=wave,
                                phase="timed", pd=row["pd"], sample=sample, index=row["index"]), diagnostic))
        result.append(batch)
    return dict(route=placement, domains=domains, begin_ns=begin, ready_ns=ready, end_ns=done, wall_ns=done-begin,
                loaded=loaded, after=after, retired=retired,
                warm=[dict(pd=pd, **numerics(output[0], refs[pd], blobs, dict(context, route=placement, waves=waves,
                           phase="warm", pd=pd, sample=pd), diagnostic)) for pd, output in warm],
                waves=result, graph_calls_by_pd=[counts[pd]+int(pd in domains) for pd in (0, 1)])


@torch.no_grad()
def main(args):
    fixture_folder = args.out/"fixture"
    api, key, ir, plan, weights, _, _, x, net = prepare(args, fixture_folder)
    diagnostic = args.frozen_policy is not None
    admit(key, diagnostic=diagnostic)
    key["budget"]["pd1"] = {name: list(reversed(value)) if isinstance(value, list) else value
                            for name, value in key["budget"]["pd0"].items()}
    blobs = args.out/"payloads"
    blobs.mkdir()
    waves = {}
    held = independent_inputs(args, key["fixture"])
    for name, input_rows, tokens in (("calibration", x, key["fixture"]["ids"]), ("holdout", held, HOLDOUT_IDS)):
        directory = args.out/name
        directory.mkdir()
        samples = [torch.roll(input_rows, shifts=shift, dims=0).contiguous() for shift in range(16)]
        refs = [net(sample) for sample in samples]
        data = dict(tokens=tokens, inputs=[write_data(directory/f"x{i:02}.f32", sample) for i, sample in enumerate(samples)],
                    references=[write_data(directory/f"ref{i:02}.f32", ref) for i, ref in enumerate(refs)])
        require(len(set(data["inputs"])) == 16, "resident wave input diversity")
        waves[name] = samples, refs, data
    require(not set(waves["calibration"][2]["inputs"]) & set(waves["holdout"][2]["inputs"]),
            "resident crossover holdout leakage")
    samples, refs, data = waves["calibration"]
    approved = json.loads(args.frozen_policy.read_bytes()) if diagnostic else None
    if diagnostic:
        require(key["backend"] == "sdk" and approved["failed_transaction"] == FAILED_TRANSACTION
                and approved["calibration_inputs"] == data["inputs"]
                and approved["calibration_references"] == data["references"]
                and approved["holdout_inputs"] == waves["holdout"][2]["inputs"]
                and approved["holdout_references"] == waves["holdout"][2]["references"],
                "diagnostic input or reference digest changed")
        save(args.out/"frozen-policy.json", approved)
    calibration = [session(api, ir, plan, weights, key, candidate, samples, refs, CALIBRATION_WAVES, blobs,
                           dict(cohort="calibration", arm=i), diagnostic) for i, candidate in enumerate(ORDER)]
    tuning = args.out/"calibration"/"arms.json"
    save(tuning, dict(data, arms=calibration))
    fresh = calibrate(calibration, sdk=key["backend"]=="sdk")
    proof = digest(tuning.read_bytes())
    policy = approved["policy"] if diagnostic else fresh
    decision_proof = approved["calibration_sha256"] if diagnostic else proof
    samples, refs, data = waves["holdout"]
    hold = {}
    for horizon in HOLDOUT_WAVES:
        cold = bind(key, policy, horizon, decision_proof, diagnostic=diagnostic)
        warm = bind(key, policy, horizon, decision_proof, resident=True, diagnostic=diagnostic)
        selected = cold["route"]
        other = "replicas" if selected == "pd0" else "pd0"
        hold[str(horizon)] = dict(cold_route=selected, warm_route=warm["route"], cold_plan=cold, warm_plan=warm,
                                  arms=[session(api, ir, plan, weights, key, candidate, samples, refs, horizon, blobs,
                                                dict(cohort="holdout", arm=i), diagnostic)
                                        for i,candidate in enumerate((selected, other, other, selected))])
    calls = [sum(arm["graph_calls_by_pd"][pd] for arm in
                 (*calibration, *(arm for group in hold.values() for arm in group["arms"]))) for pd in (0, 1)]
    save(args.out/"crossover.json", dict(schema=1, backend=key["backend"], calibration_sha256=proof, policy=policy,
                                        fresh_policy=fresh, diagnostic_only=diagnostic,
                                        holdouts=dict(data, horizons=hold), graph_calls_by_pd=calls))
    save(args.out/"verified.json", verify(args.out))
    if diagnostic:
        print("FW17_CROSSOVER_DIAGNOSTIC_REJECTED", key["backend"], proof, flush=True)
        raise SystemExit(2)
    print("FW17_CROSSOVER_PASS", key["backend"], proof, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for field in ("lib", "model", "upstream", "out"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--arena", type=int, default=64 << 20)
    cli.add_argument("--offline", action="store_true")
    cli.add_argument("--lock-fds", nargs=2, type=int)
    cli.add_argument("--lock-paths", nargs=2, type=Path)
    cli.add_argument("--frozen-policy", type=Path, help="keep an audited failed window's same input and route order")
    main(cli.parse_args())
