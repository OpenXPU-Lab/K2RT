# SPDX-License-Identifier: Apache-2.0
"""Recompute the public multi17 projection fixtures and validate device timing rows."""

from argparse import ArgumentParser
from functools import lru_cache
import json
from math import isclose
from pathlib import Path
from statistics import median
from struct import unpack

from compiler.portfolio import digest as seal
from compiler.v04.multi17 import product_spans
from examples.reuse13.flash15.deep_fixture import reference
from examples.reuse13.flash15.residual_probe import error
from examples.reuse13.multi17_run import ARMS, IMAGE_PINS, NO_ACTIVITY, ORDER, digest, make_fixture, require, result_bytes, tiles
from examples.reuse13 import multi17_three_run


RECORD = Path(__file__).with_name("multi17_evidence.json")


def verify_row_profile(profile, evidence):
    """Verify that a published profile contains precisely its model-scope observations."""
    precisions = {"paired": ("multi17_pass", tuple(ARMS)), "three": ("multi17_three_pass", ("three",))}
    variant = profile.get("variant")
    require(variant in precisions and evidence["schema"] == "k2rt.multi17.components.v1", "row profile evidence scope")
    event, arms = precisions[variant]
    selected = [row for row in evidence["components"] if row["event"] == event and row["fixture"] == "model"]
    holdout = [row for row in evidence["components"] if row["event"] == event and row["fixture"] == "holdout"]
    def key(row):
        return row["pd"], tuple(row["shape"])
    require(selected and holdout and {row["receipt_sha256"] for row in selected}.isdisjoint(
                row["receipt_sha256"] for row in holdout) and not {key(row) for row in selected}.intersection(map(key, holdout)),
            "row calibration and holdout overlap")
    expected = {}
    for row in selected:
        require(row["raw_verified"] is True and row["images"] == profile["images"] and key(row) not in expected,
                "row profile image, case identity or raw verification differs")
        original = {name: value for name, value in row.items()
                    if name not in {"case_id", "receipt_sha256", "tasks", "raw_verified", "negative_sha256"}}
        samples = {arm: [run["elapsed_ns"] for run in row["runs"] if run["arm"] == arm] for arm in arms}
        expected[key(row)] = dict(pd=row["pd"], shape=row["shape"], arena=row["arena_bytes"], samples=samples,
                                  report_sha256=seal(original))
    actual = {key(row): row for row in profile["entries"]}
    require(len(actual) == len(profile["entries"]) and actual == expected,
            "row profile differs from its ordered calibration observations")
    return dict(variant=variant, calibration_cases=len(expected), holdout_cases=len(holdout))


@lru_cache(maxsize=32)
def oracle(three, rows, k, n, pitch, fixture):
    source, weights = make_fixture(rows, k, n, fixture + "-digits" if three else fixture)
    values = unpack(f"<{rows * k}f", source)
    activations = tuple(values[i:i + k] for i in range(0, len(values), k))
    fp64, dual = zip(*(reference(weights, row, row) for row in activations), strict=True)
    if not three:
        raw = result_bytes(dual, n, pitch)
        negative = result_bytes((dual[0], (0.,) * n, *dual[2:]), n, pitch)
        return {arm: raw for arm in ARMS}, [error(a, b) for a, b in zip(dual, fp64, strict=True)], negative
    triple = tuple(multi17_three_run.three_reference(weights, row) for row in activations)
    outputs = {arm: result_bytes(result, n, pitch) for arm, result in (("pairs", dual), ("three", triple))}
    errors = {arm: [error(a, b) for a, b in zip(result, fp64, strict=True)]
              for arm, result in (("pairs", dual), ("three", triple))}
    return outputs, errors, None


def same_errors(report, reference):
    return len(report) == len(reference) and all(a["differing_words"] == b["differing_words"]
        and all(isclose(a[key], b[key], rel_tol=1e-12) for key in ("relative_l2", "max_abs"))
        for a, b in zip(report, reference, strict=True))


def component(case, raw=None):
    event, fixture = case["event"], case["fixture"]
    require(event in ("multi17_pass", "multi17_three_pass") and fixture in ("smoke", "model", "holdout"),
            "multi17 component scope")
    three = event == "multi17_three_pass"
    arms = multi17_three_run.ARMS if three else ARMS
    order = multi17_three_run.ORDER if three else ORDER[:6] if fixture == "smoke" else ORDER
    pins = multi17_three_run.IMAGE_PINS if three else IMAGE_PINS
    require(case["images"] == {name: entry[1] for name, entry in pins.items()}
            and case["synthetic_nonzero_positions_per_k32"] == 2, "multi17 image or fixture identity")
    rows, k, n, pitch = case["shape"]
    require(rows in ((2, 4, 6) if three else (4, 7)) and case["pd"] in (0, 1), "multi17 rows or owner")
    product_spans((2, n, k // 32, pitch))
    outputs, metrics, negative = oracle(three, rows, k, n, pitch, fixture)
    if three:
        require(all(same_errors(case["fp64_per_arm"][arm], result) for arm, result in metrics.items())
                and max(m["relative_l2"] for m in metrics["three"]) <= .001, "three-digit Float64 oracle")
    else:
        require(same_errors(case["fp64_per_token"], metrics) and max(m["relative_l2"] for m in metrics) <= .001,
                "two-digit Float64 oracle")
    launches = {arm: 2 * len(tuple(tiles(rows, width))) for arm, width in arms.items()}
    require(tuple(run["arm"] for run in case["runs"]) == order, "multi17 physical run order")
    extra = launches["quad"] if case.get("negative_checked") else 0
    if extra:
        require(case["negative_sha256"] == digest(negative), "multi17 invalid-token output")
        if raw is not None:
            require((raw / "negative.f32").read_bytes() == negative, "multi17 invalid-token retained bytes")
    dispatch = sum(launches[arm] for arm in order) + extra
    require(case["tasks"] == [dispatch if pd == case["pd"] else 0 for pd in (0, 1)], "multi17 physical tasks")
    for i, run in enumerate(case["runs"]):
        arm, counts = run["arm"], run["counters"]
        require(run["elapsed_ns"] > 0 and counts["launch_attempts"] == counts["launches"] == launches[arm]
                and counts["waits"] == 1 and all(counts[name] == 0 for name in NO_ACTIVITY)
                and run["bitwise"] and run["output_sha256"] == digest(outputs[arm]), "multi17 result or timed interval")
        if raw is not None:
            require((raw / f"output-{i}.f32").read_bytes() == outputs[arm], "multi17 retained bytes")
    timings = {arm: median(run["elapsed_ns"] for run in case["runs"] if run["arm"] == arm) for arm in arms}
    require(case["median_ns"] == timings, "multi17 arm medians")
    return dict(pd=case["pd"], shape=case["shape"], fixture=fixture, timings_ns=timings,
                complete_words=len(order) * rows * n, negative_checked=bool(extra))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--record", type=Path, default=RECORD)
    cli.add_argument("--profile", type=Path, action="append", help="verify a row policy profile against the model-scope observations")
    cli.add_argument("--raw", nargs=2, action="append", metavar=("CASE_ID", "DIRECTORY"))
    args = cli.parse_args()
    record = json.loads(args.record.read_bytes())
    raw = {name: Path(path) for name, path in args.raw or ()}
    ids = [case["case_id"] for case in record["components"]]
    require(record["schema"] == "k2rt.multi17.components.v1" and len(ids) == len(set(ids)) and set(raw) <= set(ids),
            "invalid multi17 component ledger")
    for path in args.profile or ():
        print(json.dumps(verify_row_profile(json.loads(path.read_bytes()), record)))
    for case in record["components"]:
        print(json.dumps(component(case, raw.get(case["case_id"])), allow_nan=False))


if __name__ == "__main__":
    main()
