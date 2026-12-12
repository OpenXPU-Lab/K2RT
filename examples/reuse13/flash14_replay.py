# SPDX-License-Identifier: Apache-2.0
"""Recompute a FlashAttention graph result or check the published device record."""

from argparse import ArgumentParser
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from statistics import median
import json

from .flash14 import IMAGE_SHA256, READBACK_MODE, compare_output, fixture, require, spans
from .flash14_prepare import UPSTREAM_COMMIT


def verify_case(record, *, outputs=None):
    pd, keys, block, prefix = (record[name] for name in ("pd", "keys", "block", "visible"))
    require(record["event"] == "flash14_pass" and pd in (0, 1), "Flash14 report identity")
    spans(keys, block)
    require(len(prefix) == 4 and all(type(value) is int and 0 <= value <= keys for value in prefix), "Flash14 prefix")
    add_residual = "residual_image_sha256" in record
    if add_residual:
        from . import flash14_residual

        require(record["residual_image_sha256"] == flash14_residual.ROWS_IMAGE_SHA256, "Flash14 row image identity")
    tasks = 2 + 3 * (keys // block) + int(add_residual)
    runs, checks = record["runs"], record["outputs"]
    require(bool(runs) and set(checks) == {item["mode"] for item in runs} <= {"fenced", "continuous"},
            "Flash14 graph comparison membership")
    captured = {item["mode"]: index for index, item in enumerate(runs)}
    if "readback_mode" in record or "readback_run_index" in record:
        require(record.get("readback_mode") == READBACK_MODE and record.get("readback_run_index") == captured,
                "Flash14 output scope must be each arm's final run")
    require(record["paired_bitwise"] == (len(checks) == 2), "Flash14 bitwise flag")
    require(len({info["output_sha256"] for info in checks.values()}) == 1, "Flash14 output identities differ")
    if add_residual:
        require(len({info["residual_output_sha256"] for info in checks.values()}) == 1, "Flash14 residual outputs differ")
    for item in runs:
        timings = item["host_launch_and_wait_ns"]
        require(type(timings) is int and timings > 0, "Flash14 timing interval")
        c = item["counters"]
        require(c["launches"] == c["launch_attempts"] == tasks
                and c["waits"] == (1 if item["mode"] == "continuous" else tasks), "Flash14 graph operation counts")
        for key in ("h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes", "code_d2h_bytes",
                    "allocations", "releases", "bindings"):
            require(c[key] == 0, f"Flash14 resident graph activity {key}")
    for mode, values in checks.items():
        require(isfinite(values["rel_l2"]) and 0 <= values["rel_l2"] <= 0.003
                and isfinite(values["max_abs"]) and 0 <= values["max_abs"] <= 0.0006, "Flash14 recorded FP64 bounds")
        timing = [item["host_launch_and_wait_ns"] for item in runs if item["mode"] == mode]
        require(record["median_ns"][mode] == median(timing), "Flash14 recorded median")
    if "physical_tasks" in record:
        require(record["physical_tasks"] == [tasks * len(runs) * int(i == pd) for i in (0, 1)],
                "Flash14 physical dispatch counts")
    if outputs is not None:
        _, _, expected, _ = fixture(keys, block, prefix)
        received = []
        for mode, values in checks.items():
            raw = (outputs / mode / "y.bin").read_bytes()
            replay = compare_output(raw, expected, prefix)
            require(replay["output_sha256"] == values["output_sha256"] and
                    all(isclose(replay[key], values[key], rel_tol=2e-8, abs_tol=4e-12)
                        for key in ("rel_l2", "max_abs")), f"Flash14 independent numerical replay for {mode}")
            if add_residual:
                out = (outputs / mode / "residual.f32").read_bytes()
                require(out == flash14_residual.oracle(raw)["residual_y"]
                        and sha256(out).hexdigest() == values["residual_output_sha256"], "Flash14 residual replay")
            received.append(raw)
        require(len(set(received)) == 1, "Flash14 replay output bytes differ")
    return {"keys": keys, "block": block, "launches_per_run": tasks, "runs": len(runs), "paired": len(checks) == 2,
            "adds_residual": add_residual, "readback_run_index": captured}


def main():
    parser = ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--recorded", type=Path)
    source.add_argument("--run", type=Path)
    args = parser.parse_args()
    if args.recorded:
        info = json.loads(args.recorded.read_bytes())
        require(info["images"] == IMAGE_SHA256 and info["upstream"] == UPSTREAM_COMMIT, "Flash14 published image identities")
        results = [verify_case(entry) for entry in info["cases"]]
    else:
        results = [verify_case(json.loads((args.run / "flash14.json").read_bytes()), outputs=args.run)]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
