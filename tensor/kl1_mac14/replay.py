# SPDX-License-Identifier: Apache-2.0
"""Recompute compact MAC fixture hashes and check resident timing records."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

from compiler.v04 import mac14, mac14_pipe, stacked
from tensor.kl1_isa8.admission import require
from .fixture import fixture
from .pipe_proof import BATCH_PINS, DUAL_PINS, PINS as PIPE_PINS
from .proof import PINS


def verify(archive):
    require(archive["schema"] == 1 and bool(archive["cases"]), "compact MAC record schema")
    banks = {"mac": PINS["product"]["bin"], "pipe": PIPE_PINS["bin"], "batch": BATCH_PINS["bin"], "dual": DUAL_PINS["bin"]}
    used, summaries = set(), []
    for case in archive["cases"]:
        n, k = case["shape"]
        stacked.product_spans((3, 1, 32, n, k, 1))
        require(case["logical_weight_bytes"] == n * k, "MAC logical byte denominator")
        _, _, reference = fixture(n, k, case["high_magnitude"])
        require(sha256(reference).hexdigest() == case["output_sha256"], "MAC exact FP32 oracle digest")
        order = [run["kernel"] for run in case["runs"]]
        half = list(dict.fromkeys(order))
        require(3 <= len(half) <= 5 and half == ["xdnn", "mac", "pipe", "batch", "dual"][:len(half)]
                and order in (half, half + half[::-1]), "MAC comparator schedule order")
        used.update(half[1:])
        spans = {"mac": mac14.product_spans, "pipe": mac14_pipe.product_spans,
                 "batch": mac14_pipe.batch_spans, "dual": mac14_pipe.batch_spans}
        for mode in half[1:]:
            spans[mode]((n, k))
        require(case["pd"] in (0, 1) and case["physical_tasks"] == [len(order) * int(pd == case["pd"]) for pd in (0, 1)],
                "MAC physical launch count")
        for run in case["runs"]:
            sample, counters = run["elapsed_ns"], run["counters"]
            require(type(sample) is int and sample > 0, "MAC timing interval")
            require(counters["launches"] == counters["launch_attempts"] == counters["waits"] == 1,
                    "MAC command accounting")
            require(not any(counters[key] for key in ("h2d_bytes", "d2h_bytes", "copy_bytes", "allocations", "bindings")),
                    "MAC resident timing interval")
        summaries.append(dict(shape=(n, k), output_sha256=case["output_sha256"], physical_tasks=case["physical_tasks"]))
    require(archive["images"] == {name: banks[name] for name in used}, "MAC published image pins")
    return summaries


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(json.loads(args.record.read_bytes())), indent=2))
