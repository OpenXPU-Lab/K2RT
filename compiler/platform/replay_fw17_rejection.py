# SPDX-License-Identifier: Apache-2.0
"""Recompute the resident SDK FP32 rejection and verify the framework admission block."""

from argparse import ArgumentParser
from copy import deepcopy
import json
import math
from pathlib import Path
import re

from crossover17 import FAILED_TRANSACTION, admit
from routes import require


SHA = re.compile("[0-9a-f]{64}")
CROSSB = "9d700a0f6a47800425ac31dad9d948520ed77ae2b4d727399845607accad1e18"
DIAGNOSTIC_JOURNAL = "f51f8d00c2206878c9acfbe9e5c076220b2ac7079a63e77faf0d6890d948fb59"


def replay(data):
    require(data["schema"] == 1 and data["source"]["crossa"] == FAILED_TRANSACTION
            and data["source"]["crossb"] == CROSSB and data["source"]["rejected_journal"] == DIAGNOSTIC_JOURNAL
            and all(SHA.fullmatch(pin) for pin in data["source"].values()) and data["worker_exits"] == [1, 2]
            and data["safe_drain"] is True, "crossover rejection provenance")
    require(data["tolerance"] == [1e-4,1e-4] and data["calibration"] == dict(checked_values=5677056,rejected=0)
            and data["diagnostic_queues"] == [11388,3822], "crossover rejection gate or device count")
    positions = None
    ratios = []
    total = 0
    require([row["sample"] for row in data["samples"]] == list(range(16)), "crossover rejection sample inventory")
    for record in data["samples"]:
        sample, count = (record[name] for name in ("sample", "occurrences"))
        require(SHA.fullmatch(record["output_sha256"]) and type(count) is int and count > 0,
                "crossover rejected payload")
        total += count
        found = set()
        for row, col, actual, expected in record["words"]:
            error = abs(actual-expected)
            ratio = error/(1e-4+1e-4*abs(expected))
            require(math.isfinite(ratio) and ratio>1 and 0<=row<32 and 0<=col<896, "crossover word did not reject")
            found.add(((row-sample)%32,col))
            ratios.append(ratio)
        require(len(found)==len(record["words"])==9, "crossover rejected word coverage")
        if positions is None:
            positions = found
        require(found == positions and {c for _,c in found} == {490}, "crossover row/column mapping")
    require(total == 972 and data["rejected_by_route"] == {"pd0":484,"replicas":488},
            "crossover rejected request scope")
    try:
        admit(data["admission_key"])
    except ValueError as error:
        require("FP32 holdout" in str(error), "crossover admission failed for an unrelated reason")
    else:
        raise ValueError("crossover rejected configuration unexpectedly admitted")
    return dict(status="rejected", rejected_outputs=total, failing_words=9*total, unique_positions=sorted(positions),
                max_normalized_error=max(ratios), diagnostic_queues=data["diagnostic_queues"])


def self_test(data):
    for keys, bad, reason in ((("tolerance",0),1e-3,"gate"),
                              (("samples",0,"words",0,2),0,"did not reject"),
                              (("worker_exits",1),0,"provenance"),
                              (("source","crossb"),"0"*64,"provenance"),
                              (("source","rejected_journal"),"0"*64,"provenance"),
                              (("admission_key","platform","libxpuapi.so","sha256"),"0"*64,"unexpectedly admitted")):
        broken = deepcopy(data)
        current = broken
        for field in keys[:-1]:
            current = current[field]
        if reason == "did not reject":
            bad = current[3]
        current[keys[-1]] = bad
        try:
            replay(broken)
        except ValueError as error:
            require(reason in str(error), "rejection control failed an unrelated gate")
        else:
            raise ValueError("accepted a corrupted crossover rejection")
    return 6


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path, nargs="?", default=Path(__file__).with_name("fw17-rejection.json"))
    cli.add_argument("--self-test", action="store_true", help="test the rejection and its negative controls")
    args = cli.parse_args()
    record = json.loads(args.evidence.read_bytes())
    result = replay(record)
    if args.self_test:
        result["negative_controls"] = self_test(record)
    print(json.dumps(result,indent=2))
    if not args.self_test:
        raise SystemExit(2)
