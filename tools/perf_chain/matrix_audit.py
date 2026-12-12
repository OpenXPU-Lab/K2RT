"""Audit resident projection timings and regenerate generic fixture words offline."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np

from analyze import check, ns, sha


def regenerate(n, k, t):
    rng = np.random.default_rng(7093 + n * 17 + k + t)
    scales = rng.uniform(-.05, .05, (n, k // 32)).astype("<f2")
    codes = rng.integers(-128, 128, (n, k // 32, 32), dtype=np.int8)
    activations = rng.uniform(-1, 1, (t, k)).astype("<f4")
    q8 = np.concatenate((scales.reshape(n, k // 32, 1).view(np.uint8), codes.view(np.uint8)), axis=2)
    dense = (scales.astype(np.float32)[:, :, None] * codes.astype(np.float32)).reshape(n, k)
    ref = np.zeros((t, n), dtype="<f4")
    for coeff, weight in zip(activations.T, dense.T, strict=True):
        np.add(ref, np.multiply.outer(coeff, weight), out=ref)
    return [sha(x.tobytes()) for x in (q8, activations, ref)]


def summarize(path):
    data = path.read_bytes()
    receipt = json.loads(data)
    check(receipt["passed"], "matrix receipt failed admission or recovery")
    cases = []
    for case in receipt["cases"]:
        request = case["request"]
        check(case["passed"] and not case["rc"] and case["delta"] == request["expected"], "matrix case failure")
        for pd in (0, 1):
            before, after = (case[name]["devices"][str(pd)] for name in ("pre", "post"))
            counts = [b - a for a, b in zip(before["issued_by_queue"], after["issued_by_queue"], strict=True)]
            check(min(counts) >= 0 and sum(counts) == case["delta"][pd] and after["state"] == "RUNNING" and
                  after["error"] == "no error" and not (after["sessions"] or after["hbm_pages"] or after["resets"]),
                  "matrix queue evidence or recovery mismatch")
        check(sha(case["stdout"].encode()) == case["stdout_sha256"], "matrix event bytes incomplete")
        lines = case["stdout"].splitlines()
        check(lines[-1] == "matrix_pass", "missing completion marker")
        events = {row["event"]: row for row in map(json.loads, lines[:-1])}
        word_check, close = (events[name] for name in ("word_check", "close"))
        samples = word_check["samples"]
        n, k, t = (word_check[name] for name in ("n", "k", "t"))
        cpu = regenerate(n, k, t)
        check(cpu == word_check["sha256"] and word_check["fp32_words"] == n * t, "fixture words could not be regenerated")
        check(sum(case["delta"]) == len(samples) == close["before"]["launches"] == close["before"]["waits"], "matrix count mismatch")
        check(not (close["before"]["failed"] or close["before"]["pending_mask"] or close["before"]["ambiguous_mask"]),
              "uncertain matrix completion")
        by_route = defaultdict(dict)
        used = set()
        for sample in samples:
            counters = sample["counters"]
            check(counters["launches"] == counters["launch_attempts"] == counters["waits"] == 1, "matrix sample count mismatch")
            check(not (counters["copy_bytes"] or counters["h2d_bytes"] or counters["d2h_bytes"]), "transfer in resident clock")
            elapsed = ns(sample, "elapsed_ns")
            check(0 < ns(counters, "launch_ns") + ns(counters, "wait_ns") <= elapsed, "matrix child timing exceeds host wall")
            key = sample["label"], sample["round"]
            check(key not in used, "duplicate matrix route/round")
            used.add(key)
            by_route[sample["label"]][sample["round"]] = elapsed
        check(set(by_route) == set(word_check["payload_bytes"]) and len({len(items) for items in by_route.values()}) == 1,
              "unbalanced matrix route coverage")
        check(all(sorted(rounds) == list(range(len(rounds))) for rounds in by_route.values()), "incomplete warm round sequence")
        by_route = {route: [values[i] for i in range(1, len(values))] for route, values in by_route.items()}
        anchor = "base" if "base" in by_route else "interleave"
        baseline = median(by_route[anchor])
        results = {route: dict(samples_ns=values, median_ns=median(values), percent_vs_anchor=100 * (median(values) / baseline - 1),
                               weight_payload_B=word_check["payload_bytes"][route])
                   for route, values in by_route.items()}
        cases.append(dict(case=request["id"], shape=[n, k, t], anchor=anchor, verified_fp32_words_per_launch=n*t,
                          expected_output_sha256=cpu[2], sample_count=len(samples), results=results))
    return dict(receipt_sha256=sha(data), timing="resident host launch and wait, round 0 excluded",
                numerics="exact output checked by the worker; regenerated CPU fixture SHA-256",
                cases=cases)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.receipt)
    args.json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
