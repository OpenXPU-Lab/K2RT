# SPDX-License-Identifier: Apache-2.0
"""Generate Q4 reuse fixtures and run one admitted, controller-owned comparison."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

from compiler.v04.packed_graph import compile_card
from compiler.v04.packed_math import pack_activation_codes, prepare_weights, reference_fp32
from examples.kl1_v04.harness import parse_grants
from runtime.native import counter_delta
from runtime.packed import PackedSession
from .q4_repack import CommunityQ4, DEVICE_CASES, DEVICE_ORDER, DEVICE_SAMPLES, device_fixture


def fixture_plan(m, k, n, mode, pd):
    weights, x = device_fixture(m, k, n, mode)
    activation = pack_activation_codes(x, m, k, mode, layout="compact")
    native_weights = prepare_weights(weights, n, k, mode, use_numpy=False)
    (domain,) = compile_card(activation, (native_weights,), (pd,), objective="request")
    blobs = dict(weights=weights, activation=x, reference=reference_fp32(activation, weights, n, mode))
    plan = dict(m=m, k=k, n=n, mode=mode,
                launch_shapes=[list(cmd.arguments[4:]) for cmd in domain.commands[:-1]],
                sha256={key: sha256(blob).hexdigest() for key, blob in blobs.items()})
    return plan, blobs


def prepare(output, pd):
    output.mkdir()
    inventory = {}
    for name, m, k, n, mode in DEVICE_CASES:
        plan, blobs = fixture_plan(m, k, n, mode, pd)
        case = output / name
        case.mkdir()
        for key, value in blobs.items():
            (case / (key + ".bin")).write_bytes(value)
        (case / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        inventory[name] = plan["launch_shapes"]
    print(json.dumps(inventory, indent=2))


def run(args):
    plan = json.loads(args.plan.read_bytes())
    k, n, m, mode = (plan[key] for key in ("k", "n", "m", "mode"))
    if (m, k, n, mode) not in tuple(case[1:] for case in DEVICE_CASES):
        raise ValueError("Q4 comparison case is not in the qualification set")
    expected, _ = fixture_plan(m, k, n, mode, args.pd)
    if plan != expected:
        raise ValueError("Q4 comparison plan differs from the deterministic fixture")

    def fixture(name):
        payload = args.plan.with_name(name + ".bin").read_bytes()
        if sha256(payload).hexdigest() != plan["sha256"][name]:
            raise ValueError("packed fixture identity: " + name)
        return payload

    raw, act, reference = (fixture(key) for key in ("weights", "activation", "reference"))
    activation = pack_activation_codes(act, m, k, mode, layout="compact")
    community = CommunityQ4(args.library, args.library_sha256)
    grants, _ = parse_grants(args.grants, {args.pd})
    image = args.image.read_bytes()
    args.out.mkdir()
    results, old_weights = [], None
    for arm, packer in enumerate(DEVICE_ORDER):
        begin = perf_counter_ns()
        weights = community.weights(raw, n, k, mode) if packer == "community" else prepare_weights(raw, n, k, mode)
        packing_ns = perf_counter_ns() - begin
        if old_weights is None:
            old_weights = weights
        elif weights != old_weights:
            raise ValueError("community Q4 packed weight bytes differ")
        with PackedSession(args.native, args.native_sha256, grants, image, activation, (weights,),
                           strategy="auto", memory="hbm", objective="request") as session:
            geometry = [list(cmd.arguments[4:]) for domain in session.domains for cmd in domain.commands[:-1]]
            if geometry != plan["launch_shapes"]:
                raise ValueError("runtime packed graph differs from admitted launch shapes")
            before = session.native.report()
            elapsed = []
            for _ in range(DEVICE_SAMPLES):
                start = perf_counter_ns()
                session.run()
                elapsed.append(perf_counter_ns() - start)
            after = session.native.report()
            counters = counter_delta(before, after)
            launched = DEVICE_SAMPLES * len(geometry)
            if (counters["launch_attempts"] != launched or counters["launches"] != launched
                    or counters["waits"] != DEVICE_SAMPLES
                    or any(counters[key] for key in ("h2d_bytes", "d2h_bytes", "copy_bytes", "bindings", "allocations"))
                    or any(after[key] for key in ("failed", "pending_mask", "ambiguous_mask"))):
                raise ValueError("packed resident execution counters")
            (output,) = session.outputs()
            target = args.out / f"arm{arm}-{packer}"
            target.mkdir()
            (target / "y.bin").write_bytes(output)
            if output != reference:
                raise ValueError("packed Q4 output differs from the ordered FP32 oracle")
            session.verify_storage()
        results.append(dict(packer=packer, pack_ns=packing_ns, resident_launch_and_wait_ns=elapsed,
                            counters=counters, output_sha256=sha256(output).hexdigest()))
    report = dict(event="q4_reuse13_pass", pd=args.pd, shape=[m, k, n], mode=mode, arms=results)
    (args.out / "q4-reuse13.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", type=Path, help="write three fixture bundles to a new directory")
    action.add_argument("--plan", type=Path, help="run one previously admitted fixture")
    paths = ("native", "grants", "image", "library", "out")
    for file in paths:
        cli.add_argument("--" + file, type=Path)
    for pin in ("native-sha256", "library-sha256"):
        cli.add_argument("--" + pin)
    cli.add_argument("--pd", type=int, choices=(0, 1), required=True)
    args = cli.parse_args()
    if args.prepare:
        prepare(args.prepare, args.pd)
    else:
        if not all(getattr(args, key) for key in (*paths, "native_sha256", "library_sha256")):
            cli.error("device execution requires provider, grants, image, adapter, both digests and a new output directory")
        run(args)
