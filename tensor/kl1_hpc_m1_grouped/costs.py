# SPDX-License-Identifier: Apache-2.0
"""Recompute paired resident product costs from the public timing ledger."""

import argparse
import json
from pathlib import Path
from statistics import median

from compiler.v04.group20 import supports


SCHEMA = "k2rt.hpc.m1.grouped.costs.v1"


def summarize(hot_pairs):
    expected = set(range(1, 25))
    if len(hot_pairs) != 24 or {pair["pair"] for pair in hot_pairs} != expected:
        raise ValueError("the M1 confirmation requires pairs 1 to 24")
    if any(type(pair[arm]) is not int or pair[arm] < 1 for pair in hot_pairs for arm in ("control", "candidate")):
        raise ValueError("M1 confirmation elapsed times must be positive integer nanoseconds")
    orders = {order: [p for p in hot_pairs if p["first"] == order] for order in ("control", "candidate")}
    if any(len(pairs) != 12 for pairs in orders.values()):
        raise ValueError("the M1 confirmation requires twelve pairs in each order")
    return dict(control_median_ns=median(p["control"] for p in hot_pairs),
                candidate_median_ns=median(p["candidate"] for p in hot_pairs),
                paired_ratio_median=median(p["control"] / p["candidate"] for p in hot_pairs),
                paired_ratio_median_by_order={order: median(p["control"] / p["candidate"] for p in pairs)
                                               for order, pairs in orders.items()})


def verified_cases(ledger):
    if ledger["schema"] != SCHEMA:
        raise ValueError("unknown M1 cost ledger")
    for case in ledger["cases"]:
        n, k, head = case["n"], case["k"], case["output_head"]
        if (not supports(n, k, output_head=head) or type(case["pd"]) is not int or case["pd"] not in (0, 1)
                or case["weight_bytes"] != n * (k // 32) * 34 or case["additional_weight_bytes"] != 0
                or case["control_launches"] != 1 or case["candidate_launches"] != (2 if head else 1)
                or case["waits"] != 1 or case["bitwise_readbacks"] != 52):
            raise ValueError("M1 case metadata differs from its admitted route")
        for field, actual in summarize(case["hot_pairs"]).items():
            if case[field] != actual:
                raise ValueError(f"M1 cost summary differs for {case['case']} {field}")
        yield case


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("ledger", type=Path)
    path = cli.parse_args().ledger
    for case in verified_cases(json.loads(path.read_bytes())):
        print(f"PD{case['pd']} {case['case']}: {case['control_median_ns']:g} -> "
              f"{case['candidate_median_ns']:g} ns, {case['paired_ratio_median']:.4f}x")
