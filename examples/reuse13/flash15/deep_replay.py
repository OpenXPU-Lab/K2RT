# SPDX-License-Identifier: Apache-2.0
"""Recompute the deep paired projection readback digests and numerical checks."""

from argparse import ArgumentParser
import json
from pathlib import Path
from statistics import median
from struct import pack, unpack

from examples.reuse13.flash14 import require

from .__main__ import NO_ACTIVITY, digest
from .deep_fixture import EMBED, EXPAND, input_bytes, matrices, reference
from .deep_run import IMAGE_SHA256, ORDER
from .residual_probe import error


EXPECTED_LAUNCHES = (12, 23)
EXPECTED_ROUTES = {
    "k2rt_residual15_pack": 8, "k2rt_block8": 10, "k2rt_residual15_merge": 10, "k2rt_rows12": 7,
}
MAX_REL_L2 = 0.001


def cpu(mode):
    x = unpack(f"<{EMBED}f", input_bytes())
    up, down = matrices(mode)
    up_f64, hidden = reference(up, x, x)
    full_f64, output = reference(down, up_f64, hidden)
    local_f64, local = reference(down, hidden, hidden)
    require(pack(f"<{EMBED}f", *output) == pack(f"<{EMBED}f", *local), "deep local reference consistency")
    expected = pack(f"<{EXPAND}f", *hidden), pack(f"<{EMBED}f", *output)
    checks = dict(up=error(hidden, up_f64), down_on_device_input=error(output, local_f64),
                  full=error(output, full_f64))
    require(all(values["relative_l2"] <= MAX_REL_L2 for values in checks.values()), "deep FP64 gate")
    return expected, checks


def verify_case(case, outputs=None):
    report = case["run"]
    mode, owner = report["mode"], report["pd"]
    require(mode in (16, 18) and owner in (0, 1) and report["event"] == "deep15_pass"
            and report["dimensions"] == [EMBED, EXPAND, EMBED] and report["synthetic_weights"] is True
            and report["images"] == IMAGE_SHA256 and tuple(report["launches"]) == EXPECTED_LAUNCHES
            and report["routes"] == EXPECTED_ROUTES, "deep graph identity")
    require(report["arena_bytes"] == {16: [13971456, 13677312], 18: [7680000, 7385856]}[mode],
            "deep guarded arena sizes")
    dispatches = [len(ORDER) * sum(EXPECTED_LAUNCHES) * int(i == owner) for i in (0, 1)]
    require(case["controller_dispatches"] == dispatches, "deep controller dispatch counts")
    runs = report["runs"]
    require(tuple(step["policy"] for step in runs) == ORDER, "deep ABBA order")
    expected, checks = cpu(mode)
    hashes = list(map(digest, expected))
    require(case["device_output_sha256"] == [hashes] * len(ORDER), "deep controller output identities")
    samples = {}
    for i, step in enumerate(runs):
        require(step["output_sha256"] == hashes and step["checks"] == checks, "deep independent CPU replay")
        parts = dict(full=sum(EXPECTED_LAUNCHES)) if step["policy"] == "continuous" else dict(
            up=EXPECTED_LAUNCHES[0], down=EXPECTED_LAUNCHES[1])
        require(step["timing"].keys() == parts.keys(), "deep timed interval boundaries")
        total = 0
        for part, launches in parts.items():
            timing = step["timing"][part]
            counters = timing["counters"]
            require(timing["pd"] == owner and type(timing["elapsed_ns"]) is int and timing["elapsed_ns"] > 0
                    and counters["launches"] == counters["launch_attempts"] == launches and counters["waits"] == 1
                    and all(counters[key] == 0 for key in NO_ACTIVITY), "deep timing or resident counters")
            total += timing["elapsed_ns"]
        samples.setdefault(step["policy"], []).append(total)
        if outputs is not None:
            retrieved = tuple((outputs / f"{name}-{i}.f32").read_bytes() for name in ("hidden", "output"))
            require(retrieved == expected, "deep retrieved FP32 words")
    require(report["medians_ns"] == {key: median(values) for key, values in samples.items()}, "deep reported medians")
    return dict(mode=mode, controller_dispatches=dispatches, recorded_readbacks=2 * len(runs),
                raw_readbacks_checked=2 * len(runs) if outputs is not None else 0)


def verify(record, outputs):
    require(record["schema"] == 1 and record["device_readback_scope"] == "hidden_and_output_each_run"
            and record["max_relative_l2"] == MAX_REL_L2 and record["timing"] == "prepared_submit_and_complete"
            and record["fixture"] == dict(kind="deterministic_synthetic", potential_nonzero_weights_per_k32=2,
                                          device_product="dense"),
            "deep recorded evidence scope")
    modes = tuple(case["run"]["mode"] for case in record["cases"])
    require(modes == (16, 18) and outputs.keys() <= set(modes), "deep evidence modes")
    return tuple(verify_case(case, outputs.get(mode)) for case, mode in zip(record["cases"], modes, strict=True))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("record", type=Path)
    cli.add_argument("--outputs", nargs=2, action="append", default=[], metavar=("MODE", "DIRECTORY"))
    args = cli.parse_args()
    modes = [mode for mode, _ in args.outputs]
    if len(modes) != len(set(modes)) or any(mode not in ("16", "18") for mode in modes):
        cli.error("supply at most one readback directory for each mode 16 or 18")
    outputs = {int(mode): Path(directory) for mode, directory in args.outputs}
    print(json.dumps(verify(json.loads(args.record.read_bytes()), outputs), indent=2))
