#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify the sanitized SD1.5 W53 and XDNN comparison on an offline host."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isclose
from pathlib import Path
import re
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
ORDER = ("legacy", "xdnn", "w53", "w53", "xdnn", "legacy", "w53")
COUNTS = dict(legacy=34520, xdnn=123960, w53=34820)
NATIVE = dict(native_softmax_calls=0, fused_qk_calls=0, fullpv_calls=1440, cross_calls=640,
              geglu_calls=320, im2col_conv_calls=520)
XDNN = dict(xdnn_attention_tiles=4320, xdnn_ff=320, im2col_conv_calls=520)
OUTPUTS = dict(w53="7c968d30adb29a4ce872219c4b93ec8d301c600468df953be297eabdfc279c35",
               xdnn="9938bc740c9cd3f48d4868c8e128cc218f58d83e2a64e57798daeee3b4b8e1cd")
FILES = ("context.bin", "device-output.bin", "init_f32.bin", "k200.png", "schedule.tsv",
         *(f"step{i:02d}.bin" for i in range(1, 21)), "time.bin")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def replay(data):
    need(tuple(row["profile"] for row in data["cases"]) == ORDER, "SD14 fixed same-window order")
    need(re.fullmatch("[0-9a-f]{64}", data["evidence_sha256"]) is not None, "SD14 receipt identity")
    profiles = {profile: [] for profile in COUNTS}
    references = {}
    for row in data["cases"]:
        profile = row["profile"]
        output = row["outputs"]
        kind = "xdnn" if profile == "xdnn" else "w53"
        references[kind] = output
        inventory = sha256(json.dumps(output, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        need(set(output) == set(FILES) and all(re.fullmatch("[0-9a-f]{64}", s) for s in output.values())
             and inventory == OUTPUTS[kind], "SD14 independent output inventory")
        need(row["provider_counters"] == (XDNN if kind == "xdnn" else NATIVE)
             and row["euler_pointwise_calls"] == (0 if profile == "legacy" else 300)
             and row["vae_invocations"] == 1, "SD14 operator route")
        queues = row["queue_tasks"]
        need(len(queues) == 2 and all(len(q) == 8 and all(n >= 0 for n in q) for q in queues)
             and sum(queues[0]) == COUNTS[profile] and sum(queues[1]) == 0, "SD14 physical queue counts")
        steps = row["steps_ms"]
        need(len(steps) == 20 and all(ms > 0 for ms in steps)
             and isclose(sum(steps), row["sum_step_ms"], rel_tol=0, abs_tol=1e-8)
             and isclose(median(steps), row["p50_step_ms"], rel_tol=0, abs_tol=1e-8),
             "SD14 20-step timing inventory")
        need(0 < row["to_png_s"] <= row["to_exit_s"] and 0 < sum(steps) <= row["to_png_s"] * 1000
             and row["peak_hbm_pages"][0] > 0 and row["peak_hbm_pages"][1] == 0
             and 0 <= row["relative_retirement_s"] < 12, "SD14 timing and retirement")
        profiles[profile].append(row["to_png_s"])
    differ = next(name for name in FILES if name not in ("device-output.bin", "k200.png")
                  and references["w53"][name] != references["xdnn"][name])
    need(differ == data["comparison_reference_first_difference"] == "step01.bin", "SD14 numerical divergence")
    summary = {}
    for profile, times in profiles.items():
        summary[profile] = dict(repetitions=len(times), to_png_s=times, median_png_s=median(times),
                                png_range_s=[min(times), max(times)])
    need(summary == data["summary"], "SD14 recomputed timing summary")
    return dict(cases=len(ORDER), to_png=summary, first_trajectory_difference=differ,
                xdnn_over_w53=summary["xdnn"]["median_png_s"]/summary["w53"]["median_png_s"])


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--fixture", type=Path, default=ROOT / "docs/research/sd14.json")
    args = cli.parse_args()
    print(json.dumps(replay(json.loads(args.fixture.read_bytes())), indent=2))


if __name__ == "__main__":
    main()
