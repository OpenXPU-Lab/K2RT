# SPDX-License-Identifier: Apache-2.0
"""Prepare or run the public KL1 model runner using a trusted portfolio choice."""

from argparse import ArgumentParser, SUPPRESS
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))

from examples.kl1_v04.fast16_review import require
from examples.kl1_v04.fast16_portfolio import (
    choose, hardware_stack, image_catalog, pin, planned_capacity, trusted_calibration,
)


SIMD_REVIEW = "dc34c05574ddae74785673e43369c0ac0f7efa5e64b6db32ca5d9a015cf9bce2"
XDNN = "a4b161ca8747c9ca6d39c8a4ce631fb6712044234cea5a98d35095eaaf11c90e"
LOAD_ENV = {"K2RT_V04_ENABLE_SDNN": "1", "K2RT_V04_RESIDENT_IMAGES": "1", "K2RT_V04_MIXED_ENGINES": "1"}


def file_pin(path):
    with path.open("rb") as stream:
        checksum = sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def selected_decision(args):
    decision = json.loads(args.decision.read_bytes())
    unsigned = {key: value for key, value in decision.items() if key != "decision_sha256"}
    require(decision.get("decision_sha256") == pin(unsigned), "decision SHA-256 mismatch")
    expected = decision["calibration_file_sha256"]
    calibration = trusted_calibration(args.calibration, expected)
    require(choose(calibration, decision["capacity_budget"], calibration_sha256=expected) == decision,
            "decision does not reproduce from the trusted calibration")
    return decision


def runner_arguments(args, decision):
    """Build the command accepted by the public model runner."""
    selected = decision["selection"]["binding"]
    lower = selected["lowering"]
    bundle = args.bundle.resolve()
    options = [
        "--stage", "model", "--profile", "single-last", "--workers", "full", "--steps", "6", "--repeat", "3",
        "--simd-v2-review-sha", SIMD_REVIEW, "--simd-max-terms", "536870912", "--lane-weights", "interleave",
        "--matrix-limit=0.001", "--matrix-terms", str(lower["matrix_terms"]), "--resident", "--reloads", "1",
        "--stacked-terms", str(lower["stack_terms"]), "--wide-terms", str(lower["wide_terms"]),
        "--tiled-score", "--row-gate=vector", "--row-norm=scalar", "--replay", "--vec=simd", "--merge", "--join-rows",
        "--schedule", lower["schedule"], "--xdnn-sha256", XDNN,
    ]
    if lower["rectangular_mode"] is not None:
        options += ["--rect", lower["rectangular_mode"]]
    if lower["rect_dual_mac"]:
        options.append("--fast16-rect-mac")
    for flag, path in (
        ("--assets", bundle / "assets"), ("--weights", args.weights), ("--reference", bundle / "reference"),
        ("--simd-v2", bundle / "simd-v2"), ("--native", args.native), ("--grant", args.grant),
        ("--out", args.out), ("--matrix-images", bundle / "encoder"), ("--aux-images", bundle / "aux"),
        ("--mac14", bundle / "mac14"), ("--mac14-pipe", bundle / "mac14-pipe"),
        ("--mac14-batch", bundle / "mac14-batch"), ("--mac14-dual", bundle / "mac14-dual"),
        ("--mac14-fold", bundle / "mac14-fold"), ("--mac14-profile", bundle / "tune14.json"),
    ):
        options += [flag, str(path.resolve())]
    return [*options, "--native-sha256", selected["provider_sha256"]]


def verify_plan(plan, decision):
    selection = decision["selection"]
    expected = selection["binding"]
    verified = dict(
        model_sha256=plan["weights_sha256"], reference_sha256=plan["reference_sha256"],
        image_catalog_sha256=image_catalog(plan["images"]), command_sha256=plan["submitted_command_sha256"],
        resident_weight_payload_bytes=plan["weight_payload_bytes"], allocations=plan["allocations"],
    )
    mismatches = [key for key, value in verified.items() if expected[key] != value]
    require(not mismatches, "prepared plan differs from calibration: " + ", ".join(mismatches))
    require((plan["stage"], plan["profile"], plan["repetitions"], plan["fixed_input"], len(plan["calls"]))
            == ("model", "single-last", 3, False, 6)
            and plan["numerical_contract"] == "approximate-fp32-scaled-int8-products"
            and plan["matrix_validation_limit"] == 0.001 and plan["resident_images"], "calibrated greedy precision contract")
    lower = expected["lowering"]
    require((plan["matrix_terms"], plan["stacked_terms"], plan["wide_terms"], plan["rectangular_contract"],
             plan["card_decision"]["selected"])
            == (lower["matrix_terms"], lower["stack_terms"], lower["wide_terms"], lower["rectangular_mode"],
                lower["schedule"]), "prepared lowering differs from selected recipe")
    footprint = planned_capacity(plan["allocations"], expected["page_bytes"])
    require(len(selection["calibrated_capacity"]) == len(decision["capacity_budget"]) == 2
            and all(0 <= p <= calibrated <= budget for p, calibrated, budget in zip(
                footprint, selection["calibrated_capacity"], decision["capacity_budget"], strict=True)),
            "calibrated physical allocation budget")


def execution_environment(args, decision):
    """Pin the dependency paths used by the fresh public runner process."""
    require(platform.system() == "Linux", "device execution needs the Linux SDK and the guarded runner")
    require(args.snapshot is not None and args.sdk is not None, "device execution requires --snapshot and --sdk")
    selected = decision["selection"]["binding"]
    native = args.native.resolve()
    sdk = args.sdk.resolve()
    snapshot = json.loads(args.snapshot.read_bytes())
    module = Path("/sys/module/kunlun")
    require(snapshot["status"] == "ready" and not snapshot["compute_holders"]
            and snapshot["kernel"] == platform.release() and snapshot["host_arch"] == platform.machine()
            and snapshot["driver_srcversion"] == (module / "srcversion").read_text(encoding="ascii").strip()
            and snapshot["p2p_stub"] == (module / "parameters/kl1_p2p_stub").read_text(encoding="ascii").strip()
            and hardware_stack(snapshot, XDNN) == selected["hardware_stack_sha256"],
            "active Linux stack differs from its calibrated snapshot")
    for pd in (0, 1):
        point = snapshot["devices"][str(pd)]
        require(point["state"] == "RUNNING" and point["error"] == "no error"
                and not point["sessions"] and point["hbm_pages"] == 0
                and point["page_bytes"] == selected["page_bytes"][pd]
                and point["page_bytes"] * point["total_pages"] >= decision["selection"]["calibrated_capacity"][pd],
                "guard snapshot cannot satisfy the selected allocation")
    xre = sdk / "xre" / "so"
    xdnn = sdk / "xdnn" / "so"
    xre_pins = {entry["sha256"] for entry in snapshot["sdk"] if Path(entry["path"]).name == "libxpurt.so"}
    require(len(xre_pins) == 1, "snapshot does not bind the XRE shared object")
    xre_pin, = xre_pins
    require(file_pin(native) == selected["provider_sha256"]
            and file_pin(native.parent / "libk2rt.so") == selected["owner_sha256"]
            and file_pin(native.parent / "libxpurt.so.1") == file_pin(xre / "libxpurt.so") == xre_pin
            and file_pin(xdnn / "libxpuapi.so") == XDNN, "provider, Rust owner or SDK binary changed")
    for folder in (native.parent, xre):
        shadow = folder / "libxpuapi.so"
        require(not shadow.exists() or file_pin(shadow) == XDNN, "unexpected XDNN library in the loader path")
    folders = (native.parent, xre, xdnn)
    require(all(os.pathsep not in str(folder) for folder in folders), "invalid dynamic library directory")
    return dict(LD_LIBRARY_PATH=os.pathsep.join(map(str, folders)), **LOAD_ENV)


def verify_outputs(args, plan, decision):
    from examples.kl1_v04.check_logits import capture, compare_output, read_reference

    raw_reference = read_reference(args.bundle / "reference")
    names = {f"model-{repeat:02d}-{step:02d}.npz" for repeat in range(3) for step in range(6)}
    require({p.name for p in args.out.glob("model-*.npz")} == names, "incomplete greedy output")
    events = [json.loads(line) for line in (args.out / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    (prepared,) = [event for event in events if event["event"] == "prepared"]
    (result,) = [event["provider"] for event in events if event["event"] == "workload_pass"]
    (close,) = [event for event in events if event["event"] == "close"]
    generated = [event for event in events if event["event"] == "generation"]
    expected_ids = [raw_reference[step]["ranks"][0][0] for step in range(6)]
    require(prepared["native_sha256"] == decision["selection"]["binding"]["provider_sha256"]
            and prepared["submitted_command_sha256"] == plan["submitted_command_sha256"]
            and prepared["cpu_operator_fallback"] is False
            and result["launches"] == plan["repetitions"] * sum(call["launch_count"] for call in plan["calls"])
            and not any(result[key] for key in ("failed", "pending_mask", "ambiguous_mask"))
            and close["status"] == 0 and not close["retained"] and not close["external_recovery_required"]
            and len(generated) == 3 and all(event["generated_ids"] == expected_ids for event in generated),
            "runner graph, greedy sequence or native completion evidence")
    errors = []
    for repeat in range(3):
        for step in range(6):
            actual = capture(args.out / f"model-{repeat:02d}-{step:02d}.npz")
            measured = compare_output(actual, actual, raw_reference[step])["fp64"]
            require(measured["top1"] and measured["rel_l2"] <= 0.001, "independent output fails the FP64 gate")
            errors.append(measured["rel_l2"])
    return max(errors)


def run_checked(args, decision, argv, *, preflight):
    from examples.kl1_v04 import run

    prepare = run.prepare
    plans = []

    def checked_prepare(options):
        packaged = prepare(options)
        verify_plan(packaged[0], decision)
        plans.append(packaged[0])
        return packaged

    argv_before = sys.argv
    try:
        run.prepare = checked_prepare
        sys.argv = ["examples.kl1_v04.run", *argv, *(["--preflight"] if preflight else [])]
        run.main()
    finally:
        run.prepare = prepare
        sys.argv = argv_before
    if not preflight:
        (plan,) = plans
        error = verify_outputs(args, plan, decision)
        print(json.dumps(dict(event="fast16_independent_output_pass", decision_sha256=decision["decision_sha256"],
                              arrays=18, max_fp64_rel_l2=error)), flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--calibration", type=Path, required=True)
    cli.add_argument("--decision", type=Path, required=True)
    cli.add_argument("--bundle", type=Path, required=True)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--native", type=Path, required=True)
    cli.add_argument("--grant", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--sdk", type=Path)
    cli.add_argument("--snapshot", type=Path)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--emit-argv", action="store_true")
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--execute", action="store_true")
    cli.add_argument("--worker", action="store_true", help=SUPPRESS)
    args = cli.parse_args()
    decision = selected_decision(args)
    argv = runner_arguments(args, decision)
    if args.emit_argv:
        print(json.dumps([sys.executable, "-B", "-m", "examples.kl1_v04.run", *argv], indent=2))
    elif args.preflight:
        run_checked(args, decision, argv, preflight=True)
    else:
        fixed = execution_environment(args, decision)
        if args.worker:
            require(all(os.environ.get(k) == v for k, v in fixed.items())
                    and not any(k.startswith(("LD_", "K2RT_V04_")) and k not in fixed for k in os.environ),
                    "worker loader or execution environment differs from the approved configuration")
            run_checked(args, decision, argv, preflight=False)
        else:
            clean = {k: v for k, v in os.environ.items()
                     if not k.startswith(("LD_", "K2RT_V04_")) and k not in ("PYTHONHOME", "PYTHONPATH")}
            child = [sys.executable, "-IB", str(Path(__file__).resolve()), *sys.argv[1:], "--worker"]
            subprocess.run(child, env={**clean, **fixed}, check=True)


if __name__ == "__main__":
    main()
