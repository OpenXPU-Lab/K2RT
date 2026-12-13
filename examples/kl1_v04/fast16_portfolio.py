# SPDX-License-Identifier: Apache-2.0
"""Select measured lowering parameters for the resident full-model contract."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.kl1_v04.fast16_review import SHA, replay, require, validate


SCHEMA = "k2rt.fast16.calibration.v1"
HARDWARE = "kl1-k200-dual-pd"
CAPABILITIES = frozenset(("cl", "sdnn", "xdnn"))
CONTRACT = "natural-greedy-fp64-top1-rel-l2-0.001"
TRUSTED_CALIBRATIONS = {
    "e5b2352cf29b613781bed7f01ca28e76d056ae402e5b8ed0d1c7396a3d7c0427":
        ("1993d98166925e8f9e40bcb5f591467006ea4d96438be86ca097ed6ad79446cf", 2),
    "b24ea5ada5bdd6afddb97781c66ff46fe74f6934ba7ef393f566516fb25360f7":
        ("dcb0a87ccf59a4532702801ff724c3196e39991bbcd5447bfd8b6baa4b23e040", 6),
}
RECIPE_FIELDS = ("matrix_terms", "stack_terms", "wide_terms", "rectangular_mode", "rect_dual_mac", "schedule")
BINDING_FIELDS = ("model_sha256", "reference_sha256", "owner_sha256", "provider_sha256",
                  "provider_sources_sha256", "hardware_stack_sha256", "image_catalog_sha256",
                  "command_sha256", "page_bytes", "allocations", "resident_weight_payload_bytes", "lowering")


def pin(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()
    return sha256(raw).hexdigest()


def trusted_calibration(path, expected_sha256):
    require(expected_sha256 in TRUSTED_CALIBRATIONS, "calibration digest is outside the published trust set")
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == expected_sha256, "calibration bytes differ from the expected digest")
    selected = json.loads(raw)
    _trust(selected, expected_sha256)
    return selected


def _trust(calibration, expected_sha256):
    expected = TRUSTED_CALIBRATIONS.get(expected_sha256)
    require(expected is not None and expected == (pin(calibration), len(calibration["candidates"])),
            "calibration content differs from the published trust set")


def provider_sources(files):
    prefixes = ("src/backends/kl1/v03/", "src/backends/kl1/v04/", "src/include/",
                "src/tensor/kl1_matrix/", "src/tensor/xdnn/")
    filtered = {name: digest for name, digest in files.items() if name.startswith(prefixes)
                and name.endswith((".c", ".cpp", ".h", ".inc", ".map", ".sh"))}
    require("src/backends/kl1/v04/build_matrix.sh" in filtered, "missing matrix provider build inputs")
    return pin(filtered)


def hardware_stack(snapshot, xdnn_sha256):
    require(SHA.fullmatch(xdnn_sha256), "invalid XDNN identity")
    sdk = [entry["sha256"] for entry in snapshot["sdk"]]
    require(bool(sdk) and all(SHA.fullmatch(value) for value in sdk), "missing SDK identities")
    return pin(dict(xdnn=xdnn_sha256, sdk=sorted(sdk), **{key: snapshot[key] for key in
                    ("kernel", "host_arch", "driver_srcversion", "p2p_stub")}))


def image_catalog(images):
    return pin(sorted((int(image["pd"]), image["symbol"], image["sha256"]) for image in images))


def planned_capacity(allocations, pages):
    require(len(pages) == 2 and all(type(n) is int and n > 0 for n in pages), "invalid physical allocation granule")
    by_pd = [0, 0]
    slots = set()
    for arena in allocations:
        pd, slot, size = arena["owner"], arena["slot"], arena["allocation_bytes"]
        require(type(pd) is int and pd in (0, 1) and type(slot) is int and slot >= 0 and
                type(size) is int and size > 0 and (pd, slot) not in slots, "invalid resident allocation")
        slots.add((pd, slot))
        by_pd[pd] += (size + pages[pd] - 1) // pages[pd] * pages[pd]
    require(any(by_pd), "empty physical allocation plan")
    return by_pd


def calibration_from_review(bundle):
    candidates = []
    for row, summary in zip(bundle["rows"], replay(bundle), strict=True):
        require(summary["repeats"] == 3 and row["independent_fp64_limit"] == 0.001, "missing greedy calibration")
        binding = {key: row[key] for key in BINDING_FIELDS}
        planned = planned_capacity(binding["allocations"], binding["page_bytes"])
        observed = summary["peak_hbm_by_pd_bytes"]
        evidence = dict(
            receipt_sha256=row["receipt_sha256"], case=row["case"], tag=row["tag"],
            fp64_max_relative_l2=summary["max_fp64_relative_l2"], fp64_gate_passes=summary["fp64_gate_passes"],
            output_pins=[call["f32_sha256"] for call in row["calls"]],
        )
        candidates.append(dict(recipe=row["recipe"], binding=binding, request_ns=[r["request_ns"] for r in row["requests"]],
                               planned_hbm_by_pd_bytes=planned, observed_hbm_by_pd_bytes=observed, evidence=evidence))
    require(bool(candidates), "missing calibration rows")
    return dict(schema=SCHEMA, hardware=HARDWARE, contract=CONTRACT, candidates=candidates)


def _binding(record):
    binding = record["binding"]
    planned = planned_capacity(binding["allocations"], binding["page_bytes"])
    require(set(binding) == set(BINDING_FIELDS) and planned == record["planned_hbm_by_pd_bytes"]
            and all(SHA.fullmatch(binding[k]) for k in BINDING_FIELDS if k.endswith("_sha256") and k != "command_sha256")
            and len(binding["command_sha256"]) == 6 and all(SHA.fullmatch(h) for h in binding["command_sha256"])
            and set(binding["lowering"]) == set(RECIPE_FIELDS) and binding["resident_weight_payload_bytes"] > 0,
            "calibration binding changed")
    evidence = record["evidence"]
    require(SHA.fullmatch(evidence["receipt_sha256"]) and 0 <= evidence["fp64_max_relative_l2"] <= 0.001
            and evidence["fp64_gate_passes"] == 18
            and len(evidence["output_pins"]) == 18 and all(SHA.fullmatch(h) for h in evidence["output_pins"]),
            "numerical evidence is incomplete")
    require(len(record["request_ns"]) == 3 and all(type(ns) is int and ns > 0 for ns in record["request_ns"])
            and len(record["observed_hbm_by_pd_bytes"]) == 2 and
            all(type(n) is int and n >= 0 for n in record["observed_hbm_by_pd_bytes"])
            and sum(n > 0 for n in planned) == (1 if binding["lowering"]["schedule"] == "one" else 2),
            "invalid calibration samples")
    return binding


def choose(calibration, budget, *, calibration_sha256, capabilities=CAPABILITIES, contracts=frozenset((CONTRACT,))):
    from compiler.portfolio import Limits, Offer, Op, Registry, View, digest

    _trust(calibration, calibration_sha256)
    require(calibration["schema"] == SCHEMA and calibration["hardware"] == HARDWARE
            and calibration["contract"] == CONTRACT and len(budget) == 2
            and all(type(n) is int and n > 0 for n in budget), "unrecognized calibration or capacity limit")
    registry = Registry()
    profiles = defaultdict(list)
    seen, common, approved = set(), None, {}
    for row in calibration["candidates"]:
        binding = _binding(row)
        keys = ("model_sha256", "reference_sha256", "provider_sha256", "owner_sha256",
                "hardware_stack_sha256", "page_bytes")
        current = {k: binding[k] for k in keys}
        common = current if common is None else common
        identity = row["evidence"]["receipt_sha256"], row["evidence"]["case"]
        require(common == current and identity not in seen, "unmatched hardware/provider context or duplicate window")
        seen.add(identity)
        profiles[row["recipe"]].append(row)
    require(bool(profiles), "missing full-model calibration")
    semantic = digest(dict(model=common["model_sha256"], fp64=common["reference_sha256"], contract=CONTRACT))
    op = Op("resident-transformer", (42, 28, 5, 130560), "q8_0/f32", semantic)
    source = View("q8_0-checkpoint", "dual-pd")
    target = View("f32-last-row", "dual-pd")
    for recipe, trials in profiles.items():
        # Use the slowest window median to avoid choosing a recipe from its
        # best run, while retaining that window's original three observations.
        selected = max(trials, key=lambda row: median(row["request_ns"]))
        binding = selected["binding"]
        fixed = {k: v for k, v in binding.items() if k != "provider_sources_sha256"}
        require(all({k: v for k, v in row["binding"].items() if k != "provider_sources_sha256"} == fixed
                    for row in trials), "changed executed provider, graph or allocation within one recipe")
        peaks = tuple(max(trial[key][pd] for trial in trials for key in
                          ("planned_hbm_by_pd_bytes", "observed_hbm_by_pd_bytes")) for pd in (0, 1))
        proof = digest(trials)
        offer = Offer(recipe, (op,), source, target, HARDWARE, CAPABILITIES, CONTRACT, peaks,
                      tuple(selected["request_ns"]), proof)
        approved[recipe] = dict(binding=binding, calibrated_capacity=list(peaks), proof_sha256=proof,
                                calibration_rows=len(trials))
        registry.register(offer, lambda result=approved[recipe]: result)
    plan = registry.choose((op,), source, target, Limits(HARDWARE, capabilities, contracts, tuple(budget)))
    (result,) = plan.invoke()
    (recipe,) = plan.recipes
    record = dict(plan.record())
    record.pop("decision_sha256", None)
    record.update(recipe=recipe, selection=result, capacity_budget=list(budget),
                  calibration_sha256=digest(calibration), calibration_file_sha256=calibration_sha256)
    record["decision_sha256"] = digest(record)
    require(record["decision_sha256"] == pin({k: v for k, v in record.items() if k != "decision_sha256"}),
            "planner canonical digest differs from the executable decision format")
    return record


def verify_holdout(row, decision, calibration):
    """Validate an independent execution without adding it to calibration."""
    calibration_sha = decision["calibration_file_sha256"]
    require(choose(calibration, decision["capacity_budget"], calibration_sha256=calibration_sha) == decision,
            "holdout decision is inconsistent with its trusted source")
    reference = decision["selection"]["binding"]
    require(row["recipe"] == decision["recipe"] and row["runner_matrix_validation_limit"] == .001
            and all(row[name] == reference[name] for name in BINDING_FIELDS if name != "provider_sources_sha256"),
            "holdout did not execute the selected plan")
    require(all(row["receipt_sha256"] != x["evidence"]["receipt_sha256"] and row["tag"] != x["evidence"]["tag"]
                for x in calibration["candidates"]), "holdout must be a distinct execution")
    staged_selection = dict(recipe=row["recipe"], decision_sha256=decision["decision_sha256"],
                            rebuilt_provider_sources_sha256=row["provider_sources_sha256"])
    require(row["planner_selection_pin"] == pin(staged_selection), "holdout receipt did not pin the selected plan")
    result = validate(row)
    planned = planned_capacity(row["allocations"], row["page_bytes"])
    combined = tuple(max(a, b) for a, b in zip(planned, result["peak_hbm_by_pd_bytes"], strict=True))
    require(all(peak <= limit for peak, limit in zip(combined, decision["capacity_budget"], strict=True)),
            "holdout exceeded the selected capacity budget")
    return result


def main():
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--export", type=Path, help="create calibration rows from an independent full-model review")
    modes.add_argument("--calibration", type=Path, help="replay calibration and emit a lowering decision")
    cli.add_argument("--budget-bytes", type=int, nargs=2, metavar=("PD0", "PD1"))
    cli.add_argument("--expect-decision", type=Path)
    cli.add_argument("--expected-sha256", help="published SHA-256 pin of the LF-normalized calibration file")
    args = cli.parse_args()
    if args.export:
        out = calibration_from_review(json.loads(args.export.read_bytes()))
    else:
        if not args.budget_bytes or not args.expected_sha256:
            cli.error("--calibration requires --expected-sha256 and two explicit --budget-bytes values")
        calibration = trusted_calibration(args.calibration, args.expected_sha256)
        out = choose(calibration, args.budget_bytes, calibration_sha256=args.expected_sha256)
        if args.expect_decision:
            require(out == json.loads(args.expect_decision.read_bytes()), "replayed decision changed")
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
