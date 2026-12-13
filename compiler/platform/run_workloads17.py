#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Calibrate one pinned torch.export graph, then benchmark actual Module.forward calls."""

from argparse import ArgumentParser
from pathlib import Path
import time
import types

import torch

from crossover17 import PILOT_SCOPE, require_reviewed_inputs
from fw17_locks import held_locks
from lower import allocate, lower, require
from portfolio_routes import replay
from routes import MODES, REQUESTS, budget, choose, digest
from run_graph import LICENSE, MODULE, check, fixture, save, write_data
from run_routes import execute, platform
from torch_resident import ResidentExport, tensor_api
from verify_routes import verify_routes
from verify_workloads17 import WORKLOADS, audit_stats, verify


PROGRAM = "78a2e7f82dc88015339ed7c913aa4c95c40a36e32598250ffc868f3bd381bbe9"


def run_arm(api, ir, plan, weights, key, route, samples, references, count, folder):
    clock = time.monotonic_ns
    begin = clock()
    module = ResidentExport(api, ir, plan, weights, key, route)
    try:
        loaded = module.stats()
        audit_stats(loaded, loaded, key, route, 0)
        outputs, calls = [], []
        for index in range(count):
            outputs.append(module(samples[index % REQUESTS]))
            calls.append(module.last_call)
        after = module.stats()
        audit_stats(after, loaded, key, route, count)
    finally:
        released = module.close()
        end = clock()
    audit_stats(released, loaded, key, route, count, True)
    require(all(a["end"] <= b["begin"] for a, b in zip(calls, calls[1:])) and
            begin < calls[0]["begin"] < calls[-1]["end"] < end, "workload clock order")
    for index, (call, output) in enumerate(zip(calls, outputs, strict=True)):
        sample = index % REQUESTS
        expected = references[sample].double()
        error = (output.double()-expected).abs()
        ratio = float((error/(1e-4+1e-4*expected.abs())).max())
        require(0 <= ratio <= 1, "workload FP32 numerical contract")
        call.update(sample=sample, output=write_data(folder/f"y{index:02}.f32", output),
                    max_abs=float(error.max()), max_normalized_error=ratio)
    return dict(route=route, begin=begin, end=end, loaded=loaded, after=after, released=released,
                calls=calls)


@torch.no_grad()
def prepare(args, cal):
    require(str(torch.__version__) == "2.11.0+cpu", "PyTorch wheel")
    if not args.offline:
        held_locks(args)
    torch.set_num_threads(1)
    module_path = args.upstream/"feed_forward.py"
    check(module_path, MODULE)
    check(args.upstream/"LICENSE", LICENSE)
    source = types.ModuleType("torchtune_feed_forward")
    exec(compile(module_path.read_bytes(), str(module_path), "exec"), source.__dict__)
    report = {}
    x, net = fixture(args.model/"model.safetensors", report, source)
    samples = [torch.roll(x, shifts=index, dims=0).contiguous() for index in range(REQUESTS)]
    references = [net(sample) for sample in samples]
    ir, tensors = lower(torch.export.export(net, (x,), strict=False), x)
    plan = allocate(ir)
    cal.mkdir(parents=True)
    save(cal/"plan.json", dict(ir=ir, allocation=plan))
    require(digest((cal/"plan.json").read_bytes()) == PROGRAM, "historical export plan changed")
    key = dict(backend="mock" if args.offline else "sdk", platform=platform(args.lib, args.offline),
               program=PROGRAM, fixture=report, shape=list(references[0].shape),
               handles=len(plan["shapes"]), nodes=len(ir["nodes"]), arena=args.arena,
               budget=budget(ir, plan, args.arena),
               inputs=[write_data(cal/f"x{i}.f32", sample) for i, sample in enumerate(samples)],
               reference=[write_data(cal/f"ref{i}.f32", reference) for i, reference in enumerate(references)])
    require(all(route["fits"] for route in key["budget"].values()), "both calibration routes must fit")
    save(cal/"key.json", key)
    return tensor_api(args.lib), key, ir, plan, tensors[:-1], samples, references, x, net


@torch.no_grad()
def main(args):
    cal = args.out/"calibration"
    api, key, ir, plan, weights, samples, references, _, _ = prepare(args, cal)
    require_reviewed_inputs(key, (key["inputs"], key["reference"]), PILOT_SCOPE)
    arms = []
    for i, route in enumerate(MODES):
        arm = execute(api, key, ir, plan, weights, samples, references, route, i, cal)
        arms.append(arm)
        save(cal/f"arm{i}.json", arm)
    profile = cal/"profile.json"
    collected = dict(version=1, key=key, arms=arms)
    save(profile, collected)
    save(cal/"decisions.json", {o: choose(key, collected, o) for o in WORKLOADS.values()})
    checked = verify_routes(cal)
    proof = checked["profile_sha256"]
    save(cal/"verified.json", checked)
    workloads = {}
    for count, objective in WORKLOADS.items():
        selection = replay(key, profile, proof, objective)
        selected = selection["route"]
        alternate = "rows" if selected == "pd0" else "pd0"
        row = dict(selection=selection, requests=count, arms=[])
        for i, route in enumerate((selected, alternate, alternate, selected)):
            folder = args.out/f"n{count:02}-arm{i}"
            folder.mkdir()
            result = run_arm(api, ir, plan, weights, key, route, samples, references, count, folder)
            row["arms"].append(result)
        for a, b in ((0, 3), (1, 2)):
            require([c["output"] for c in row["arms"][a]["calls"]] ==
                    [c["output"] for c in row["arms"][b]["calls"]], "workload same-route repeatability")
        workloads[str(count)] = row
    save(args.out/"workloads.json", dict(schema=1, calibration_sha256=proof, workloads=workloads))
    save(args.out/"verified.json", verify(args.out))
    print("FW17_WORKLOADS_PASS", key["backend"], proof, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for field in ("lib", "model", "upstream", "out"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--arena", type=int, default=64 << 20)
    cli.add_argument("--offline", action="store_true")
    cli.add_argument("--lock-fds", nargs=2, type=int)
    cli.add_argument("--lock-paths", nargs=2, type=Path)
    main(cli.parse_args())
