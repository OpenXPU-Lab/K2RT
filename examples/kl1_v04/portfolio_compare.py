# SPDX-License-Identifier: Apache-2.0
"""Choose a measured folded or compact route for the same resident request."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from compiler.portfolio import Limits, Offer, Op, Registry, View, digest, pin
from examples.kl1_v04.fast16_portfolio import (
    CAPABILITIES, HARDWARE, _binding as folded_binding, planned_capacity, require, trusted_calibration,
)
from examples.kl1_v04.fast16_runner import LOAD_ENV, runner_arguments as folded_arguments, verify_plan as verify_folded
from examples.reuse13.stream16_replay import plan_binding as compact_binding


FOLDED = ROOT / "docs/research/fast16-topology.json"
FOLDED_SHA256 = "b24ea5ada5bdd6afddb97781c66ff46fe74f6934ba7ef393f566516fb25360f7"
COMPACT = Path(__file__).with_name("portfolio_compact.json")
COMPACT_SHA256 = "06e1260745c913bd14fb3bd219db22ec2a16ffd780dd3e784075a397e84bdcb5"
ARITHMETIC = frozenset(("folded-nine", "folded-head6", "compact-paired"))
EXACT = "q8-original-bitwise"
TIMING = "resident-tail-wait-request-wall-ns"
KERNEL_REVIEW = "dc34c05574ddae74785673e43369c0ac0f7efa5e64b6db32ca5d9a015cf9bce2"


def compact_calibration(path=COMPACT):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == COMPACT_SHA256, "compact evidence differs from the published SHA-256")
    data = json.loads(raw)
    require(data["schema"] == "k2rt.compact-request-calibration.v1" and data["hardware"] == HARDWARE
            and data["timing"] == TIMING and data["fp64_limit"] == .001
            and data["prompt_rows"] == 28 and data["decode_calls"] == 5 and data["vocab"] == 130560
            and data["folded_ledger_sha256"] == FOLDED_SHA256
            and all(pin(data[k]) for k in ("weights_sha256", "reference_sha256", "prompt_sha256", "greedy_trace_sha256")),
            "compact calibration request contract")
    require(len(data["compact_rows"]) == 2 and {r["recipe"] for r in data["compact_rows"]} ==
            {"compact-sliced", "compact-reuse"}, "expected the two complete compact windows")
    for row in data["compact_rows"]:
        _compact_row(row, data)
    left, right = data["compact_rows"]
    require(left["receipt_sha256"] != right["receipt_sha256"]
            and left["binding"]["provider_sha256"] == right["binding"]["provider_sha256"]
            and left["fp64"] == right["fp64"], "compact original provider or exact within-family outputs changed")
    return data


def _compact_row(row, data):
    inputs = row["binding"]
    for identity in ("receipt_sha256", "manifest_sha256", "stdout_sha256", "staged_plan_sha256"):
        require(pin(row[identity]), "compact raw observation identity")
    require(inputs["weights_sha256"] == data["weights_sha256"] and inputs["reference_sha256"] == data["reference_sha256"]
            and all(pin(inputs[k]) for k in ("provider_sha256", "owner_sha256", "hardware_stack_sha256",
                                            "images_sha256", "paired_plan_sha256", "allocations_sha256"))
            and inputs["allocations_sha256"] == digest(inputs["allocations"])
            and len(inputs["commands"]) == 6 and all(map(pin, inputs["commands"]))
            and inputs["stream"] is inputs["reuse"] is (row["recipe"] == "compact-reuse")
            and row["no_operator_fallback"] is True and row["clean_retirement"] is True, "compact audited graph binding")
    require(len(row["requests"]) == 3 and len(row["calls"]) == len(row["fp64"]) == 18
            and all(pin(result["sha256"]) and pin(result["npz_sha256"]) and result["top1"] is True
                    and result["ordered_top5"] is True and 0 <= result["rel_l2"] <= .001 for result in row["fp64"]),
            "compact full-vocabulary precision")
    timed = []
    dispatched = [0, 0]
    for repeat, request in enumerate(row["requests"]):
        calls = row["calls"][repeat * 6:(repeat + 1) * 6]
        marks = request["ready_ns"]
        wall = request["request_wall_ns"]
        require(request["decode_tokens"] == 5 and request["generated_tokens"] == 6 and len(marks) == 6
                and 0 < marks[0] <= marks[-1] <= wall
                and all(a < b for a, b in zip(marks, marks[1:]))
                and request["prefill_ns"] == calls[0]["application_ns"]
                and request["decode_ns"] == sum(step["application_ns"] for step in calls[1:])
                and wall >= request["prefill_ns"] + request["decode_ns"], "compact resident timing interval")
        timed.append(wall)
        for step, call in enumerate(calls):
            require((call["repeat"], call["step"]) == (repeat, step)
                    and 0 < call["submit_wait_ns"] <= call["application_ns"]
                    and len(call["dispatch"]) == 2 and min(call["dispatch"]) > 0, "compact complete graph dispatch")
            dispatched = [a + b for a, b in zip(dispatched, call["dispatch"], strict=True)]
    require(len(row["physical_queues"]) == 2 and all(len(q) == 8 and min(q) >= 0 for q in row["physical_queues"])
            and dispatched == [sum(q) for q in row["physical_queues"]], "compact physical queue reconciliation")
    samples = row["hbm_samples"]
    require(bool(samples) and samples[0][0] == 0 and all(len(s) == 3 and min(s) >= 0 for s in samples)
            and all(a[0] < b[0] for a, b in zip(samples, samples[1:])), "compact relative HBM samples")
    planned = planned_capacity(inputs["allocations"], inputs["page_bytes"])
    observed = [max(s[pd + 1] for s in samples) for pd in (0, 1)]
    require(planned == row["planned_hbm_by_pd_bytes"] and observed == row["observed_hbm_by_pd_bytes"],
            "compact capacity from allocation plan and observed peak")
    return tuple(timed), tuple(max(a, b) for a, b in zip(planned, observed, strict=True))


def choose(budget, arithmetic, *, capabilities=CAPABILITIES, folded_path=FOLDED, compact_path=COMPACT):
    """Register complete requests in one registry under the accepted arithmetic."""
    require(arithmetic and arithmetic <= ARITHMETIC | {EXACT} and (EXACT not in arithmetic or arithmetic == {EXACT})
            and len(budget) == 2 and all(type(n) is int and n >= 0 for n in budget) and any(budget),
            "an explicit arithmetic contract and per-domain budget are required")
    folded = trusted_calibration(folded_path, FOLDED_SHA256)
    compact = compact_calibration(compact_path)
    evidence_ids = ("tag", "case", "receipt_sha256")
    require(all(all(window[k] == row["evidence"][k] for k in evidence_ids)
                and pin(window["manifest_sha256"]) and pin(window["stdout_sha256"])
                for window, row in zip(compact["folded_windows"], folded["candidates"], strict=True)),
            "folded and compact request audit disagree")
    fixture = dict(model=compact["weights_sha256"], reference=compact["reference_sha256"],
                   prompt=compact["prompt_sha256"], greedy_trace=compact["greedy_trace_sha256"], timing=TIMING)
    op = Op("resident-transformer", (42, 28, 5, 130560), "q8_0/f32", digest(fixture))
    source = View("q8_0-checkpoint", "resident-request")
    target = View("f32-last-row", "resident-request")
    catalog = Registry()
    grouped = defaultdict(list)
    envelopes = set()
    for row in folded["candidates"]:
        bind = folded_binding(row)
        require(bind["model_sha256"] == fixture["model"] and bind["reference_sha256"] == fixture["reference"],
                "folded and compact windows use different model or reference")
        envelopes.add((bind["owner_sha256"], bind["hardware_stack_sha256"], tuple(bind["page_bytes"])))
        grouped[row["recipe"]].append(row)
    for recipe, trials in grouped.items():
        selected = max(trials, key=lambda row: median(row["request_ns"]))
        bind = selected["binding"]
        family = "folded-nine" if recipe == "fold9" else "folded-head6"
        require(recipe in ("fold9", "head6-dual", "head6-dual-siblings", "head6-dual-one")
                and all({k: v for k, v in row["binding"].items() if k != "provider_sources_sha256"} ==
                        {k: v for k, v in bind.items() if k != "provider_sources_sha256"} for row in trials),
                "folded recipe was retargeted")
        peaks = tuple(max(trial[k][pd] for trial in trials for k in
                          ("planned_hbm_by_pd_bytes", "observed_hbm_by_pd_bytes")) for pd in (0, 1))
        proof = digest(trials)
        catalog.register(Offer(recipe, (op,), source, target, HARDWARE, CAPABILITIES, family, peaks,
                               tuple(selected["request_ns"]), proof),
                         lambda b=bind, p=peaks, digest_=proof, f=family: dict(
                             binding=b, calibrated_capacity=list(p), proof_sha256=digest_, arithmetic=f))
    for row in compact["compact_rows"]:
        bind = row["binding"]
        envelopes.add((bind["owner_sha256"], bind["hardware_stack_sha256"], tuple(bind["page_bytes"])))
        samples, peaks = _compact_row(row, compact)
        proof = digest(row)
        catalog.register(Offer(row["recipe"], (op,), source, target, HARDWARE, frozenset(("cl", "sdnn")),
                               "compact-paired", peaks, samples, proof),
                         lambda b=bind, p=peaks, digest_=proof: dict(
                             binding=b, calibrated_capacity=list(p), proof_sha256=digest_, arithmetic="compact-paired"))
    require(len(envelopes) == 1, "folded and compact device stack or owner differs")
    limits = Limits(HARDWARE, frozenset(capabilities), frozenset(arithmetic), tuple(budget))
    plan = catalog.choose((op,), source, target, limits)
    (selection,) = plan.invoke()
    result = dict(plan.record())
    result.pop("decision_sha256", None)
    result.update(schema="k2rt.compared-portfolio.v1", fixture=fixture, selection=selection,
                  capacity_budget=list(budget), accepted_arithmetic=sorted(arithmetic),
                  evidence_sha256=[FOLDED_SHA256, COMPACT_SHA256], runner="examples.kl1_v04.run",
                  available_capabilities=sorted(capabilities),
                  measured_windows=len(folded["candidates"]) + len(compact["compact_rows"]),
                  candidate_recipes=len(grouped) + len(compact["compact_rows"]))
    return dict(result, decision_sha256=digest(result))


def arguments(args, decision):
    if not decision["recipe"].startswith("compact-"):
        return folded_arguments(args, decision)
    binding = decision["selection"]["binding"]
    bundle = args.bundle.resolve()
    options = [
        "--stage", "model", "--profile", "single-last", "--on-pd", "0", "--workers", "full",
        "--steps", "6", "--repeat", "3", "--simd-v2-review-sha", KERNEL_REVIEW,
        "--simd-max-terms", "536870912", "--lane-weights", "interleave", "--fanout=fuse",
        "--resident", "--replay", "--tiled-score", "--row-gate=vector", "--row-norm=scalar", "--paired-all",
    ]
    if binding["stream"]:
        options += ["--stream16", "--stream16-reuse"]
    for flag, path in (
        ("--assets", bundle / "assets"), ("--weights", args.weights), ("--reference", bundle / "reference"),
        ("--simd-v2", bundle / "simd-v2"), ("--paired-images", bundle / "assets" / "paired"),
        ("--native", args.native), ("--grant", args.grant), ("--out", args.out), ("--aux-images", bundle / "aux"),
    ):
        options += [flag, str(path.resolve())]
    return [*options, "--native-sha256", binding["provider_sha256"]]


def preflight(argv, decision):
    checked = subprocess.run([sys.executable, "-B", "-m", decision["runner"], *argv, "--preflight"],
                             cwd=ROOT, capture_output=True)
    if checked.returncode:
        message = checked.stderr.decode("utf-8", "replace").strip().splitlines()
        raise ValueError(f"runner preflight exited {checked.returncode}" + (f" ({message[-1]})" if message else ""))
    plan = json.loads(checked.stdout)
    if decision["recipe"].startswith("compact-"):
        actual = compact_binding(plan, natural=True)
        bound = decision["selection"]["binding"]
        require(all(bound[k] == v for k, v in actual.items())
                and plan["paired"]["uploaded_bytes"] + plan["weight_payload_bytes"] ==
                bound["resident_weight_payload_bytes"], "compact plan differs from measured lowering")
        schedule = plan["fanout"]
    else:
        verify_folded(plan, decision)
        schedule = plan["card_decision"]["selected"]
    return dict(command_sha256=plan["submitted_command_sha256"], schedule=schedule)


def main():
    cli = ArgumentParser(description=__doc__)
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument("--allow-different-arithmetic", action="store_true")
    choice.add_argument("--exact", action="store_true", help="require bitwise evidence against the original Q8 graph")
    choice.add_argument("--arithmetic", choices=sorted(ARITHMETIC))
    cli.add_argument("--budget-bytes", type=int, nargs=2, required=True, metavar=("PD0", "PD1"))
    cli.add_argument("--no-xdnn", action="store_true", help="limit selection to the verified CL and SDNN routes")
    cli.add_argument("--preflight", action="store_true")
    for name in ("bundle", "weights", "native", "grant", "out"):
        cli.add_argument("--" + name, type=Path)
    args = cli.parse_args()
    arithmetic = ARITHMETIC if args.allow_different_arithmetic else {EXACT if args.exact else args.arithmetic}
    try:
        result = choose(args.budget_bytes, arithmetic, capabilities=CAPABILITIES - {"xdnn"} if args.no_xdnn else CAPABILITIES)
        paths = (args.bundle, args.weights, args.native, args.grant, args.out)
        if any(paths) or args.preflight:
            require(all(paths), "concrete arguments require --bundle, --weights, --native, --grant and --out")
            argv = arguments(args, result)
            output = dict(decision=result, argv=[sys.executable, "-B", "-m", result["runner"], *argv],
                          runner_environment=LOAD_ENV)
            if args.preflight:
                output["preflight"] = preflight(argv, result)
        else:
            output = result
    except ValueError as error:
        cli.error(str(error))
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
