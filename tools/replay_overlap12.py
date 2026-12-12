#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Rebuild paired independent SDNN and CL results from signed-code inputs."""
import argparse
import copy
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.networks12.overlap import fixtures
from runtime.program import IMAGES


def check(record):
    if record["schema"] != 1 or record["card"] != "K200":
        raise ValueError("scope")
    for k in ("compact", "rows"):
        if record["sha256"][k + ".bin"] != IMAGES[k]:
            raise ValueError("image")
    seen = set()
    for job in record["jobs"]:
        pd, n, reps = job["pd"], job["shape"][1], job["repeats"]
        raw = job["mode_submit_wait_ns"]
        if (job["shape"] != [8, n, 256] or (pd, n) in seen or reps != 32 or len(raw) != 48
                or [r[0] for r in raw] != [0, 1, 2, 3, 3, 2, 1, 0] * 6
                or any(type(ns) is not int or ns <= 0 for _, s, w in raw for ns in (s, w))):
            raise ValueError("invalid experiment")
        if (len(job["queues"]) != 8 or min(job["queues"]) < 0 or sum(job["queues"]) != 6 * reps * 12
                or job["delta"] != [sum(job["queues"]) * int(pd == i) for i in (0, 1)]):
            raise ValueError("queue attribution")
        output = b"".join(blob for lane in fixtures(n) for blob in lane[-1])
        if sha256(output).hexdigest() != job["output"]:
            raise ValueError("CPU oracle")
        seen.add((pd, n))
        t = [median((s + w) / (1000 * reps) for i, s, w in raw if i == k) for k in range(4)]
        yield dict(pd=pd, n=n, isolated_sdnn_us=t[0], isolated_rows_us=t[1],
                   ordered_us=t[2], independent_us=t[3], speedup=t[2] / t[3])
    if seen != {(p, n) for p in (0, 1) for n in (128, 1024, 4096)}:
        raise ValueError("incomplete matrix")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    data = json.loads((ROOT / "docs/research/overlap12.json").read_bytes())
    results = list(check(data))
    if args.self_test:
        for k, v in (("delta", [0, 0]), ("output", "0" * 64), ("mode_submit_wait_ns", [])):
            bad = copy.deepcopy(data)
            bad["jobs"][0][k] = v
            try:
                list(check(bad))
            except ValueError:
                continue
            raise SystemExit("negative control accepted")
    print(json.dumps(results))
