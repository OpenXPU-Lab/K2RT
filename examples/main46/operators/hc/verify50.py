# SPDX-License-Identifier: Apache-2.0
"""Recompute summaries from the redacted controller extract."""
import json
from pathlib import Path
from statistics import median


def validate(data):
    if data["price_eligible"] or len(data["samples"]) != 18:
        raise ValueError("scope")
    for arm in ("a", "b"):
        paired = []
        for step in (1, 2, 3):
            cases = [x for x in data["samples"] if (x["arm"], x["step"]) == (arm, step)]
            if sorted(x["phase"] for x in cases) != ["paired", "paired", "precision"]:
                raise ValueError("missing HC pair")
            for x in cases:
                if (x["launches"], x["waits"], x["same_order_mismatches"]) != (6, 1, 0):
                    raise ValueError("HC call")
                if list(map(sum, x["physical_delta"])) != [6, 0]:
                    raise ValueError("HC queue")
                if x["phase"] == "paired":
                    paired.append(x)
        for metric in ("submit_ns", "wait_ns", "submit_wait_ns", "abi_elapsed_ns"):
            if median(x[metric] for x in paired) != data["paired_medians"][arm][metric]:
                raise ValueError("HC timing")


if __name__ == "__main__":
    validate(json.loads(Path(__file__).with_name("device50.json").read_bytes()))
    print("18 HC device samples reconciled")
