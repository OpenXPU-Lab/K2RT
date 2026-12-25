# SPDX-License-Identifier: Apache-2.0
"""Recompute paired resident component measurements. No runtime or board required."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import median
from .evidence import canonical, validate


# Complete cases and original evidence identities must match this revision.
# A new calibration needs an independent review before this inventory changes.
PUBLISHED = {
    "prefill": "1822cfa478ab98a596ac1eb20e52546204e61fc40ee1ac8e70c5dc41801696f5",
    "four": "79ed322884294baafa64a1e62df809bb8628579dbb1d77cb4fb9079cc4bb1097",
    "match17": "ee8dcdbcb7ab0bbdc5c135c4eb3eb61c8036307aec7443f379557979455c3e68",
    "many": "18306b36a4549c9ae4b35cb94e72bf819118718abcd6fc76d30e3ef9dab16bf4",
    "dense": "db55d917316a124b02b9f4c9801e2bef2bad8528263cf6d016a33e0b7fb57c7c",
    "exact": "77895c0741896d225ec7cd434ca35cfe70a92d24be52f2f524da20f1716ed888",
    "vector": "4c57e34136c29c2947ce577de58545458b8adda8a174dde59b57bf35b1a4ea97",
}


def check(flag, reason):
    if not flag:
        raise ValueError(reason)


def interval(ab, ba, repetitions=4000):
    """Stratified non-parametric percentile interval for the median paired ratio."""
    rng = Random(20261213)
    samples = sorted(median(rng.choices(ab, k=len(ab)) + rng.choices(ba, k=len(ba)))
                     for _ in range(repetitions))
    return [samples[repetitions // 40], samples[repetitions - repetitions // 40 - 1]]


def trial_order(count, first, warmup):
    check(first in ("AB", "BA") and type(count) is int and count >= 4 and count % 2 == 0, "pair design")
    for arm in first:
        yield 0, arm
    if warmup:
        for arm in first[::-1]:
            yield -1, arm
    for pair in range(1, count + 1):
        order = first if pair % 2 else first[::-1]
        for arm in order:
            yield pair, arm


def measure(case):
    """Trials store [pair, arm, start offset ns, elapsed ns, native launch ns, native wait ns]."""
    arms = {"A": [], "B": []}
    ratios = {"AB": [], "BA": []}
    issued, end, current = case["setup_launches"], 0, []
    check(type(issued) is int and issued >= 0, "setup issue count")
    check(case["pd"] in (0, 1) and len(case["queues"]) == 2, "two domains")
    check(len(case["arms"]) == 2 and case["arms"][0] != case["arms"][1], "arms")
    check(len(case["commands"]) == 2 and all(type(x) is int and x > 0 for x in case["commands"]), "launch counts")
    check(case["transfer_bytes_in_trials"] == 0 and case["waits"] == len(case["trials"]), "timing boundary")
    check(case["stage"] in ("screen", "confirm") and (case["stage"] != "confirm" or case["pairs"] >= 20),
          "confirmation size")
    design = trial_order(case["pairs"], case["first"], case["warmup"])
    for expected, trial in zip(design, case["trials"], strict=True):
        pair, arm, start, elapsed, launch, wait = trial
        check((pair, arm) == expected and all(type(i) is int for i in (pair, start, elapsed, launch, wait)), "trial ID")
        check(start >= end and min(launch, wait) >= 0 and 0 < launch + wait <= elapsed, "overlap or invalid clocks")
        end = start + elapsed
        issued += case["commands"][arm == "B"]
        if pair > 0:
            arms[arm].append(elapsed)
            current.append(arm)
            if len(current) == 2:
                ratios["".join(current)].append(arms["A"][-1] / arms["B"][-1])
                current.clear()
    check(not current, "unpaired trajectory")
    for pd, deltas in enumerate(case["queues"]):
        check(len(deltas) == 8 and all(type(v) is int and v >= 0 for v in deltas)
              and sum(deltas) == (issued if pd == case["pd"] else 0), "unattributed physical task")
    ab, ba = ratios["AB"], ratios["BA"]
    result = dict(id=case["id"], pd=case["pd"], count=case["pairs"],
                  a_ns=median(arms["A"]), b_ns=median(arms["B"]),
                  ab=median(ab), ba=median(ba), ratio=median(ab + ba))
    if case["stage"] == "confirm":
        result["ci95"] = interval(ab, ba)
        result["confirmed"] = result["ci95"][0] > 1 and min(result["ab"], result["ba"]) > 1
    else:
        result["screened"] = min(result["ab"], result["ba"]) > 1.05
    return result


def analyze(doc):
    validate(doc)
    output, ids = [], set()
    for case in doc["cases"]:
        identity = case["id"]
        check(identity not in ids and case["window"] in doc["windows"], "duplicate or unknown window")
        ids.add(identity)
        for h in doc["windows"][case["window"]].values():
            check(len(h) == 64 and bytes.fromhex(h).hex() == h, "evidence digest")
        if "relative_l2" in case:
            check(case["relative_l2"] and all(isfinite(e) and 0 <= e <= 0.001 for e in case["relative_l2"]),
                  "numeric contract")
        output.append(measure(case))
    return output


def replay(doc):
    try:
        result = analyze(doc)
        check(PUBLISHED.get(doc["group"]) == canonical(doc), "unregistered or incomplete ledger")
        return result
    except (TypeError, IndexError, KeyError, AttributeError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError("malformed paired ledger") from exc


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("ledger", type=Path, nargs="+")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    for path in args.ledger:
        raw = path.read_bytes()
        rows = replay(json.loads(raw))
        if args.json:
            print(json.dumps(dict(sha256=sha256(raw).hexdigest(), results=rows), allow_nan=False))
            continue
        print(f"{path.name}  sha256={sha256(raw).hexdigest()}")
        print("case                                      PD pairs    A (us)    B (us)    AB    BA paired    95% interval")
        for row in rows:
            ci = ("[%5.3f,%5.3f]" % tuple(row["ci95"])) if "ci95" in row else "screen"
            print(f"{row['id']:<42} {row['pd']} {row['count']:>4} {row['a_ns']/1e3:9.2f} {row['b_ns']/1e3:9.2f}"
                  f" {row['ab']:5.2f} {row['ba']:5.2f} {row['ratio']:6.3f}  {ci}")


if __name__ == "__main__":
    main()
