# SPDX-License-Identifier: Apache-2.0
"""Local trusted calibration records, separate from authorization to run images."""
from hashlib import sha256
import json
from pathlib import Path

from compiler.v04.waves import Sample, select
from runtime.program import IMAGES


def identity(spec, provider, grants):
    # Bind weights, preprocessing, numerical oracle, provider and actual lease generation.
    return sha256(json.dumps([spec, provider, grants, IMAGES], sort_keys=True).encode()).hexdigest()


def sample(key, metric):
    variant = tuple(metric[k] for k in ("policy", "batch", "fused", "grouped", "attention", "crop", "reuse"))
    if (not metric["validation"]["bitwise"] or metric["memory"] != "auto"
            or metric["pd"] != "both" or metric["policy"] not in ("parallel", "twin", "paired")
            or metric["batch"] not in (1, 2, 4) or metric["attention"] not in ("standard", "rows", "codes")
            or any(type(variant[i]) is not bool for i in (2, 3, 5, 6))):
        raise ValueError("unqualified two-domain calibration")
    sizes = tuple(p["active"] + p["ordinary"] for p in metric["placement"])
    capacity = metric["batch"] * (2 if metric["policy"] == "parallel" else 4)
    times = tuple(pack + cycle for pack, cycle in metric["timing_ns"])
    if len(times) * capacity != metric["physical"]:
        raise ValueError("physical wave denominator")
    return Sample(key, variant, capacity, sizes, times)


def apply(args, spec, grants, count):
    if args.pd != "both" or args.memory != "auto":
        raise ValueError("profile scope")
    key = identity(spec, args.native_sha256, grants)
    samples = (Sample(row["key"], tuple(row["variant"]), row["capacity"],
                      tuple(row["owner_bytes"]), tuple(row["wave_ns"]))
               for row in json.loads(args.profile.read_bytes()))
    variant = select(samples, key, count, (args.budget,) * 2, p95_limit_ns=args.p95_ns)
    args.policy, args.batch, args.fused, args.grouped, args.attention, crop, reuse = variant
    args.no_crop, args.no_reuse = not crop, not reuse


if __name__ == "__main__":
    from argparse import ArgumentParser
    from dataclasses import asdict

    cli = ArgumentParser(description=__doc__)
    cli.add_argument("metric", nargs="+", type=Path)
    options = cli.parse_args()
    metrics = [json.loads(p.read_bytes()) for p in options.metric]
    print(json.dumps([asdict(sample(m["profile_key"], m)) for m in metrics]))
