# SPDX-License-Identifier: Apache-2.0
"""Select a measured Stream16 model route and verify its actual graph binding."""

from argparse import ArgumentParser
from functools import partial
import json
from pathlib import Path

from compiler.portfolio import Limits, Offer, Op, Registry, View, digest, pin
from examples.kl1_v04.archives import CALL_HASHES, REFERENCE, VOCAB, WEIGHTS
from examples.reuse13.stream16_replay import RECORD, digest as file_digest, model, plan_binding, require


CALIBRATION_SHA256 = "68994ef3c82041c1a2b0af6f7dd3632b63964cc163029fe67f73864b4af58cf8"
CAPABILITIES = frozenset(("cl", "sdnn", "resident-replay", "explicit-host-staging"))
CONTRACT = "paired-k32-fixed-trajectory-fp32"
FLAGS = {
    "sliced": ("--paired-all",),
    "stream": ("--paired-all", "--stream16"),
    "reuse": ("--paired-all", "--stream16", "--stream16-reuse"),
}


def calibrated_rows(path=RECORD):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    require(file_digest(raw) == CALIBRATION_SHA256, "stream16 calibration digest mismatch")
    record = json.loads(raw)
    require(record["schema"] == "k2rt.stream16.v1", "stream16 calibration schema")
    trials = {row["scope"]: row for row in record["models"]}
    expanded, reuse = trials["all"], trials["reuse"]
    for row in (expanded, reuse):
        model(row)
        require(all(step["control"]["bitwise"] and step["control"]["different_fp32_words"] == 0
                    for step in row["steps"]), "calibration models must share the bitwise contract")
    common = expanded["arms"]["stream"]
    require(common == reuse["arms"]["stream"]
            and [step["logits_sha256"] for step in expanded["steps"]] == [step["logits_sha256"] for step in reuse["steps"]],
            "expanded and reuse controls differ")
    rows = {**expanded["arms"], "reuse": reuse["arms"]["reuse"]}
    require(len({row["receipt_sha256"] for row in rows.values()}) == len(rows)
            and len({row["hardware_sha256"] for row in rows.values()}) == 1
            and len({row["native_sha256"] for row in rows.values()}) == 1
            and all(row["recipe"] == recipe for recipe, row in rows.items()), "calibration hardware or recipe mismatch")
    return expanded, rows


def lowering(recipe, row):
    return dict(recipe=recipe, flags=list(FLAGS[recipe]), graph=row["command_binding"],
                native_sha256=row["native_sha256"], physical_tasks=row["tasks"],
                calibration_receipt_sha256=row["receipt_sha256"])


def choose(budget, *, path=RECORD, recipes=tuple(FLAGS), hardware=None):
    expanded, rows = calibrated_rows(path)
    require(recipes and len(recipes) == len(set(recipes)) and set(recipes) <= set(FLAGS), "unknown or duplicate recipe")
    stack = rows["sliced"]["hardware_sha256"]
    require(pin(stack) and (hardware is None or pin(hardware)), "invalid hardware stack identity")
    logical = digest(dict(weights=WEIGHTS, reference=REFERENCE, graph_rows=CALL_HASHES,
                          outputs=[step["logits_sha256"] for step in expanded["steps"]]))
    ops = (Op("minicpm5-model-fixed-request", (28, 5, VOCAB), "q8_0+f32", logical),)
    source = View("fixed-token-ids", "host")
    target = View("complete-final-row-logits-f32", "host")
    limits = Limits(hardware or stack, CAPABILITIES, frozenset((CONTRACT,)), tuple(budget))
    registry = Registry()
    for recipe in recipes:
        row = rows[recipe]
        peak = tuple(max(a, b) for a, b in zip(row["planned_hbm"], row["sampled_hbm"], strict=True))
        proof = digest(dict(recipe=recipe, contract=CONTRACT, trial=row, calibration=CALIBRATION_SHA256))
        offer = Offer(recipe, ops, source, target, stack, CAPABILITIES, CONTRACT, peak,
                      (row["request_wall_ns"],), proof)
        registry.register(offer, partial(lowering, recipe, row))
    result = registry.choose(ops, source, target, limits)
    binding, = result.invoke()
    decision = dict(selection=result.record(), lowering=binding, peak_hbm_bytes=list(result.offers[0].peak),
                    calibration_sha256=CALIBRATION_SHA256, hardware_sha256=stack, budget_bytes=list(limits.budget),
                    objective="fixed request wall time after resident setup", samples_per_recipe=1)
    return dict(decision, decision_sha256=digest(decision))


def verify_lowered(decision, prepared, calls=None):
    """Optional calls are the actual in-memory Launch/Copy/Wait graph lists."""
    expected = decision["lowering"]
    actual = plan_binding(prepared)
    require(actual == expected["graph"], "selected and prepared command, image or allocation binding differ")
    if calls is not None:
        from examples.kl1_v04.run import command_digest

        require([command_digest(call) for call in calls] == actual["commands"], "actual graph commands changed")


def verify_journal(decision, events):
    """Check the prepared digest and completion of a run journal."""
    def one(name):
        selected = [event for event in events if event["event"] == name]
        require(len(selected) == 1, "journal missing or repeated " + name)
        return selected[0]

    prepared = one("prepared")
    verify_lowered(decision, prepared)
    selected = decision["lowering"]
    require(prepared["native_sha256"] == selected["native_sha256"]
            and not prepared["cpu_operator_fallback"] and prepared["inter_domain_route"] == "explicit_host_staging"
            and one("physical_launch_views_validated")["replay"], "journal execution identity")
    calls = [event for event in events if event["event"] == "call"]
    require(len(calls) == len(CALL_HASHES), "journal did not execute all model calls")
    dispatched = [0, 0]
    for step, (event, plan) in enumerate(zip(calls, prepared["calls"], strict=True)):
        for name, count in plan["launches"].items():
            dispatched[int(name.split(":", 1)[0])] += count
        report = event["execute_counters"]
        require(event["step"] == step and event["repeat"] == 0 and event["passed"]
                and report["launches"] == report["launch_attempts"] == plan["launch_count"], "journal call did not match graph")
    final = one("paired_capture_complete")["provider"]
    close = one("close")
    require(dispatched == selected["physical_tasks"] and sum(dispatched) == final["launches"] == final["launch_attempts"]
            and final["pd_mask"] == 3 and not any(final[key] for key in ("pending_mask", "ambiguous_mask", "failed"))
            and close["before"] == final and close["status"] == 0 and not close["retained"]
            and not close["external_recovery_required"] and one("fixed_trajectory")["mode"] == "tail_wait"
            and [event["passed"] for event in events if event["event"] == "guards"] == [True, True],
            "journal retirement or safety checks")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--budget-bytes", type=int, nargs=2, required=True, metavar=("PD0", "PD1"))
    cli.add_argument("--recipe", choices=FLAGS, action="append")
    cli.add_argument("--hardware-sha256", help="select only if the supplied stack identity matches the calibration")
    cli.add_argument("--calibration", type=Path, default=RECORD)
    verify = cli.add_mutually_exclusive_group()
    verify.add_argument("--preflight", type=Path, help="verify model runner --preflight JSON")
    verify.add_argument("--journal", type=Path, help="verify an executed model's events.jsonl")
    args = cli.parse_args()
    result = choose(args.budget_bytes, path=args.calibration, recipes=tuple(args.recipe or FLAGS), hardware=args.hardware_sha256)
    if args.preflight:
        verify_lowered(result, json.loads(args.preflight.read_bytes()))
    if args.journal:
        verify_journal(result, [json.loads(line) for line in args.journal.read_bytes().splitlines()])
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
