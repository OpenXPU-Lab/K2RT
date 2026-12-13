# SPDX-License-Identifier: Apache-2.0
"""Check a Flash15 report and optionally replay every downloaded classifier row."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median

from examples.reuse13.flash15.graph import Graph, input_bytes, network
from examples.reuse13.flash14 import require
from examples.reuse13.flash14_prepare import UPSTREAM_COMMIT

from .__main__ import IMAGE_SHA256, NO_ACTIVITY, ORDER, place, validate_causality
from .oracle import Cpu, compare_logits, logical_output


def verify(record, output_directory=None):
    mode_sequences = tuple((entry["mode"], entry["input"]) for entry in record["runs"])
    require(record["event"] == "flash15_pass" and record["model"] == "two-block-causal-transformer"
            and mode_sequences == ORDER and record["images"] == IMAGE_SHA256, "Flash15 report identity")
    graph = Graph(record["pd"], input_bytes())
    _, _, arena, _ = place(graph)
    require(record["launches"] == len(graph.launches) and record["arena_bytes"] == arena.size,
            "Flash15 report graph geometry")
    cpu = {variant: logical_output(network(Cpu(), input_bytes(variant))) for variant in ("base", "early", "late")}
    validate_causality(cpu["base"], cpu["early"], cpu["late"])
    require(record["abba_bitwise"] is True
            and record["input_controls"] == dict(early_reaches_last=True, no_future_leak=True), "Flash15 report controls")
    timings = {"fenced": [], "continuous": []}
    for index, ((mode, variant), run) in enumerate(zip(ORDER, record["runs"], strict=True)):
        counts = run["counters"]
        require(counts["launch_attempts"] == counts["launches"] == record["launches"]
                and counts["waits"] == (record["launches"] if mode == "fenced" else 1)
                and all(counts[key] == 0 for key in NO_ACTIVITY), "Flash15 recorded transfer or launch count")
        reference = cpu[variant]
        exact = compare_logits(reference, reference)
        exact["top1"] = list(exact["top1"])
        require(run["logits_sha256"] == sha256(reference).hexdigest()
                and run["checks"]["full"] == exact, "Flash15 complete CPU result")
        flash = run["checks"]["flash"]
        require(len(flash) == len(graph.check_attention), "Flash15 recorded attention count")
        for attention in flash:
            require(all(isfinite(attention[key]) and 0 <= attention[key] <= bound
                        for key, bound in (("rel_l2", 0.003), ("max_abs", 0.0006))),
                    "Flash15 recorded attention accuracy")
        if output_directory is not None:
            require((output_directory / f"logits-{index}.f32").read_bytes() == reference, "Flash15 readback differs")
        elapsed = run["elapsed_ns"]
        require(type(elapsed) is int and elapsed > 0, "Flash15 recorded timing")
        if variant == "base":
            timings[mode].append(elapsed)
    require(record["median_ns"] == {mode: median(values) for mode, values in timings.items()},
            "Flash15 recorded median")
    return dict(pd=graph.pd, complete_graphs=len(ORDER), launches_per_graph=len(graph.launches),
                same_logits=True, controls=True, raw_logits_checked=output_directory is not None)


def verify_record(record, output_directory=None):
    require(record["schema"] == 1 and record["upstream"] == UPSTREAM_COMMIT
            and record["geometry"] == dict(tokens=4, layers=2, hidden=64, ffn=128, heads=4, head_width=64,
                                           keys=32, prefix=[1, 2, 3, 4], classes=10)
            and record["timing"] == "prepared_graph_submit_and_complete"
            and record["readback_scope"] == "all_six_rounds_device_digest", "Flash15 evidence scope")
    run = record["run"]
    result = verify(run, output_directory)
    require(record["controller_dispatches"] == [len(ORDER) * run["launches"] * (i == run["pd"]) for i in (0, 1)]
            and record["device_digests"] == [entry["logits_sha256"] for entry in run["runs"]],
            "Flash15 receipt counts or six digest records")
    first, second = record["prior_attempts"]
    require(first == dict(profile="uncalibrated", status="numeric_failure", controller_dispatches=[275, 0],
                          failed_run_index=4, failed_input="early", rel_l2=0.024827459182322282,
                          max_abs=0.083984375, max_abs_limit=0.08, final_comparison_completed=False),
            "Flash15 original fixture failure scope")
    require(second == dict(profile="calibrated", status="provider_build_failed", missing_source="provider_direct.inc",
                           controller_dispatches=None, final_comparison_completed=False),
            "Flash15 failed provider build evidence scope")
    return dict(result, saved_device_digests=len(record["device_digests"]), prior_attempts=2)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    cli.add_argument("--outputs", type=Path)
    args = cli.parse_args()
    record = json.loads(args.report.read_bytes())
    check = verify_record if "schema" in record else verify
    print(json.dumps(check(record, args.outputs), indent=2))
