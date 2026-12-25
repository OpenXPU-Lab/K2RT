#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Execute balanced placement trials and a separate request-wave holdout."""

from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import time

import torch

from crossover17 import JOINT_SCOPE, require_reviewed_inputs
from joint17 import ORDERS, choose
from routes import digest, require
from run_graph import save, write_data
from run_workloads17 import prepare
from torch_resident import ResidentExport
from verify_joint17 import verify
from verify_workloads17 import audit_stats


sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"runtime/scheduler"))
from resident_queue import ReplicaQueue


CALIBRATION = tuple(range(16))
HOLDOUT = tuple(range(17, 30))


class TorchLane:
    def __init__(self, api, ir, plan, weights, key, placement):
        self.placement = placement
        self.module = ResidentExport(api, ir, plan, weights, key, placement)
        self.retired = None

    def run(self, source, box):
        box.append(self.module(source))
        return self.module.last_call

    def stats(self):
        return self.module.stats()

    def close(self):
        self.retired = self.module.close()


def receipts(value, reference, path):
    expected = reference.double()
    error = (value.double()-expected).abs()
    ratio = float((error/(1e-4+1e-4*expected.abs())).max())
    require(0 <= ratio <= 1, "joint raw output tolerance")
    return dict(output=write_data(path, value), max_abs=float(error.max()), max_normalized_error=ratio)


def arm(api, ir, plan, weights, key, route, samples, references, folder):
    folder.mkdir()
    domains = (0, 1) if route == "replicas" else (0,)
    lanes = {}

    def create(pd):
        lane = TorchLane(api, ir, plan, weights, key, f"pd{pd}" if route == "replicas" else route)
        lanes[pd] = lane
        return lane

    begin = time.monotonic_ns()
    queue = ReplicaQueue(domains, create)
    try:
        loaded = queue.stats()
        if len(domains) == 2:
            require(loaded[0]["pd"][0]["pid"] != loaded[1]["pd"][1]["pid"], "replicas share a physical worker")
        warm = []
        for pd, state in zip(domains, loaded, strict=True):
            audit_stats(state, state, key, lanes[pd].placement, 0)
            output = []
            queue.call(pd, "run", samples[pd], output)
            value, = output
            warm.append(receipts(value, references[pd], folder/f"warm{pd}.f32"))
        outputs = [[] for _ in samples]
        timed = queue.run(zip(samples, outputs, strict=True))
        measured = timed["requests"]
        count = {pd: sum(row["pd"] == pd for row in measured) for pd in domains}
        require(all(count.values()) and [row["index"] for row in measured] == list(range(len(samples))),
                "joint actual scheduler request coverage")
        after = queue.stats()
        for row in measured:
            require(timed["begin_ns"] <= row["begin"] < row["graph_begin"] < row["graph_end"] <
                    row["end"] <= timed["end_ns"], "joint request boundaries")
        for pd in domains:
            rows = sorted((r for r in measured if r["pd"] == pd), key=lambda r: r["begin"])
            require(all(a["end"] <= b["begin"] for a, b in zip(rows, rows[1:])), "owner concurrent reuse")
    finally:
        queue.close()
        end = time.monotonic_ns()
    require(not queue.owners and not queue.quarantined, "joint owner retirement")
    retired = [lanes[pd].retired for pd in domains]
    for j, pd in enumerate(domains):
        for state, release in ((after[j], False), (retired[j], True)):
            audit_stats(state, loaded[j], key, lanes[pd].placement, count[pd]+1, release)
    for i, ((value,), reference) in enumerate(zip(outputs, references, strict=True)):
        measured[i].update(receipts(value, reference, folder/f"y{i:02}.f32"))
    graph_calls = [sum(record["pd"][pd]["waits"] for record in retired) for pd in (0, 1)]
    return dict(route=route, setup_through_teardown_ns=end-begin, domains=list(domains), requests=measured,
                begin_ns=timed["begin_ns"], end_ns=timed["end_ns"], loaded=loaded, after=after, retired=retired,
                graph_calls_by_pd=graph_calls, warm=warm, scheduled_by_pd=count)


@torch.no_grad()
def main(args):
    fixture = args.out/"fixture"
    api, key, ir, plan, weights, _, _, x, net = prepare(args, fixture)
    key["budget"]["pd1"] = {name: list(reversed(value)) if isinstance(value, list) else value
                            for name, value in key["budget"]["pd0"].items()}
    fixture_key = digest((fixture/"key.json").read_bytes())
    waves = {}
    for name, shifts in (("calibration", CALIBRATION), ("holdout", HOLDOUT)):
        folder = args.out/name
        folder.mkdir()
        samples = [torch.roll(x, shifts=position, dims=0).contiguous() for position in shifts]
        refs = [net(sample) for sample in samples]
        source_sha = [write_data(folder/f"x{i:02}.f32", value) for i, value in enumerate(samples)]
        ref_sha = [write_data(folder/f"ref{i:02}.f32", value) for i, value in enumerate(refs)]
        require(len(set(source_sha)) == len(samples), "joint input diversity")
        waves[name] = (samples, refs, source_sha, ref_sha)
    require(not set(waves["calibration"][2]) & set(waves["holdout"][2]), "holdout includes a tuning input")
    scope = [waves[name][2:] for name in ("calibration", "holdout")]
    require_reviewed_inputs(key, scope, JOINT_SCOPE)
    samples, refs, source_sha, ref_sha = waves["calibration"]
    arms = [arm(api, ir, plan, weights, key, route, samples, refs, args.out/"calibration"/f"arm{i}")
            for i, route in enumerate(ORDERS)]
    for a, b in ((0, 5), (1, 4), (2, 3)):
        require([r["output"] for r in arms[a]["requests"]] == [r["output"] for r in arms[b]["requests"]],
                "joint repeated arm numerical identity")
    raw = args.out/"calibration"/"arms.json"
    save(raw, dict(arms=arms, input_sha256=source_sha, reference_sha256=ref_sha, fixture_key_sha256=fixture_key))
    proof = digest(raw.read_bytes())
    selected = choose(key, arms, len(CALIBRATION), proof, wave_scope=scope)
    samples, refs, source_sha, ref_sha = waves["holdout"]
    final = [arm(api, ir, plan, weights, key, route, samples, refs, args.out/"holdout"/f"arm{i}")
             for i, route in enumerate((selected["route"], "pd0"))]
    calls = [sum(result["graph_calls_by_pd"][pd] for result in (*arms, *final)) for pd in (0, 1)]
    save(args.out/"joint.json", dict(schema=1, decision=selected, calibration_sha256=proof,
                                    fixture_key_sha256=fixture_key, holdout=dict(arms=final, input_sha256=source_sha,
                                    reference_sha256=ref_sha), graph_calls_by_pd=calls, backend=key["backend"]))
    save(args.out/"verified.json", verify(args.out))
    print("FW17_JOINT_PASS", key["backend"], proof, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for field in ("lib", "model", "upstream", "out"):
        cli.add_argument(field, type=Path)
    cli.add_argument("--arena", type=int, default=64 << 20)
    cli.add_argument("--offline", action="store_true")
    cli.add_argument("--lock-fds", nargs=2, type=int)
    cli.add_argument("--lock-paths", nargs=2, type=Path)
    main(cli.parse_args())
