# SPDX-License-Identifier: Apache-2.0
"""Replay all eight published paired-activation readbacks without a device."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median
from struct import unpack

from examples.reuse13.flash15.graph import CLASSES, TOKENS, input_bytes, network
from examples.reuse13.flash14 import require

from .__main__ import IMAGE_SHA256, NO_ACTIVITY
from .oracle import logical_output
from .residual_pins import IMAGE_PINS
from .residual_probe import OriginalContext, error
from .residual_run import ORDER


RECORDED = Path(__file__).resolve().parents[3] / "docs/research/flash15.json"
LAUNCHES = {"a8": 55, "paired": 59}
GEOMETRY = dict(tokens=4, layers=2, heads=4, head_width=64, physical_keys=32, hidden=64, classes=10,
                attention_output_projection=dict(m=4, k=128, n=64, physical_n=128, paired_physical_m=8, k_group=32))


def digest(data):
    return sha256(data).hexdigest()


def envelope(metrics):
    return metrics["relative_l2"] <= 0.03 and metrics["max_abs"] <= 0.08


def within(metrics, limits):
    return all(isfinite(metrics[k]) and 0 <= metrics[k] <= v for k, v in limits.items())


def verify_case(case, mode, payloads, prior, output_dir):
    report = case["run"]
    runs = report["runs"]
    require(report["event"] == "flash15_paired_pass" and report["mode"] == mode and report["pd"] == 0
            and report["inputs"] == "early" and tuple(row["route"] for row in runs) == ORDER,
            "paired model identity or ABBA sequence")
    count = sum(LAUNCHES[route] for route in ORDER)
    require(case["controller_dispatches"] == [count, 0]
            and case["controller_logits_sha256"] == [row["logits_sha256"] for row in runs],
            "paired independent controller counts or logits digests")
    wanted = {}
    for route in ("a8", "paired", "exact"):
        cpu = OriginalContext(route, mode, 0)
        wanted[route] = logical_output(network(cpu, input_bytes("early")))
    values = {k: unpack(f"<{TOKENS * CLASSES}f", v) for k, v in wanted.items()}
    same_cpu, projections, times, received = {}, {}, {}, []
    layer0_sources = None
    for i, (route, row) in enumerate(zip(ORDER, runs, strict=True)):
        count = row["counters"]
        require(count["launch_attempts"] == count["launches"] == LAUNCHES[route] and count["waits"] == 1
                and all(count[key] == 0 for key in NO_ACTIVITY), "paired launch, wait or transfer count")
        blob = payloads[row["logits_sha256"]]
        if output_dir is not None:
            require((output_dir / f"logits-{i}.f32").read_bytes() == blob, "retrieved paired output differs")
        received.append(blob)
        actual = unpack(f"<{TOKENS * CLASSES}f", blob)
        same = error(actual, values[route])
        wide = error(actual, values["exact"])
        require(row["full_vs_route_cpu"] == same and row["full_vs_wide"] == wide
                and row["same_contract_envelope"] is envelope(same), "paired independently recomputed accuracy")
        same_cpu[route] = same
        require(len(row["flash"]) == 2 and all(within(x, dict(rel_l2=0.003, max_abs=0.0006)) for x in row["flash"]),
                "recorded paired attention accuracy")
        entries = row["projections"]
        require(len(entries) == 4 and all(within(p["expected_vs_wide"], dict(
            relative_l2=0.0002 if route == "paired" else 1, max_abs=1, differing_words=256)) for p in entries),
                "recorded paired projection accuracy")
        sources = tuple(p["input_sha256"] for p in entries[:2])
        require(layer0_sources is None or sources == layer0_sources, "first-layer projection inputs differ")
        layer0_sources = sources
        if route in projections:
            require(entries == projections[route], "same-arm projection evidence differs")
        projections[route] = entries
        elapsed = row["elapsed_ns"]
        require(type(elapsed) is int and elapsed > 0, "paired timing interval")
        times.setdefault(route, []).append(elapsed)
    require(received[0] == received[3] and received[1] == received[2], "paired ABBA repetition")
    require(report["median_ns"] == {key: median(nums) for key, nums in times.items()}, "paired measured medians")
    require(all(a > b for a, b in zip(times["a8"], times["paired"], strict=True))
            and max(x["expected_vs_wide"]["relative_l2"] for x in projections["paired"])
            < min(x["expected_vs_wide"]["relative_l2"] for x in projections["a8"]),
            "paired timing or projection comparison")
    require(not envelope(same_cpu["a8"]) and envelope(same_cpu["paired"]) and report["original_tolerance_pass"] is True,
            "paired measured envelope outcomes")
    if mode == 16:
        require(received[1] == wanted["paired"] == wanted["exact"] and
                same_cpu["a8"]["relative_l2"] == prior["rel_l2"] and same_cpu["a8"]["max_abs"] == prior["max_abs"],
                "W8 bitwise output or original uncalibrated failure reproduction")
    else:
        require(same_cpu["paired"]["differing_words"] == 28, "W4 paired numerical scope")
    return dict(mode=mode, logits_readbacks=len(received), controller_dispatches=case["controller_dispatches"],
                paired_differing_words=same_cpu["paired"]["differing_words"], first_layer_sources=layer0_sources)


def verify(record, original, output_dirs=None):
    require(record["schema"] == 1 and record["model"] == "two-block-uncalibrated-flash15"
            and record["timing"] == "prepared_graph_submit_and_complete"
            and record["readback_scope"] == "all_eight_device_logits" and record["input"] == "early"
            and record["geometry"] == GEOMETRY and tuple(record["order"]) == ORDER
            and record["images"] == dict(IMAGE_SHA256, **IMAGE_PINS), "paired evidence scope or image identity")
    output_dirs = {} if output_dirs is None else output_dirs
    payloads = {key: bytes.fromhex(value) for key, value in record["logits_f32_le_hex"].items()}
    digests = {key for case in record["cases"] for key in case["controller_logits_sha256"]}
    require(digests == payloads.keys() and len(payloads) == 4
            and all(len(blob) == TOKENS * CLASSES * 4 and digest(blob) == key for key, blob in payloads.items()),
            "paired published logits bytes or identity")
    prior = original["prior_attempts"][0]
    require(prior["status"] == "numeric_failure" and prior["failed_input"] == "early"
            and prior["failed_run_index"] == 4 and prior["max_abs_limit"] == 0.08, "original failure scope")
    cases = [verify_case(case, mode, payloads, prior, output_dirs.get(mode))
             for case, mode in zip(record["cases"], (16, 18), strict=True)]
    require(cases[0]["first_layer_sources"] == cases[1]["first_layer_sources"],
            "W8 and W4 did not share the original first-layer inputs")
    return dict(cases=cases, verified_readbacks=sum(item["logits_readbacks"] for item in cases),
                original_w8_failure_reproduced=True, extra_readback_modes=sorted(output_dirs))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("record", type=Path)
    cli.add_argument("--flash-record", type=Path, default=RECORDED)
    cli.add_argument("--outputs", nargs=2, action="append", default=[], metavar=("MODE", "DIRECTORY"))
    args = cli.parse_args()
    ids = [m for m, _ in args.outputs]
    if len(set(ids)) != len(ids) or any(m not in ("16", "18") for m in ids):
        cli.error("supply at most one readback directory for each mode 16 or 18")
    dirs = {int(m): Path(folder) for m, folder in args.outputs}
    print(json.dumps(verify(json.loads(args.record.read_bytes()), json.loads(args.flash_record.read_bytes()), dirs), indent=2))
