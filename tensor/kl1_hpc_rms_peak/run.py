# SPDX-License-Identifier: Apache-2.0
"""Compare the fastest identical-output RMS controls and both fused routes."""

from argparse import ArgumentParser
from itertools import combinations
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from compiler.v04.commands import Launch, View, Wait, check_launch
from runtime.native import Native, counter_delta
from tensor.kl1_hpc_exact import contract as exact
from tensor.kl1_hpc_rms import contract as rms
from tensor.kl1_hpc_simd import lowering
from tensor.kl1_hpc_split.run import BUSY, GUARD, MODE, checked, kernel, poison_body, read_guarded

from .contract import CASES, NEGATIVE, SHIFTS, fixture, source_digest


TASKS = dict(A=2, B=3, C=3, D=2, E=2)


def qualify(args, data):
    proof = json.loads(checked(args.proof, args.proof_sha256))
    rms.require(proof["schema"] == 1 and proof["source_sha256"] == source_digest()
                and proof["rejected"] == {"partial": 14, "encode": 27}, "RMS peak link identity")
    row, = (case for case in proof["cases"] if case["case"] == args.case and str(args.shift) in case["candidates"])
    rms.require(row["inputs"] == list(map(rms.digest, data)), "RMS fixture proof identity")
    authorized = {"rms": rms.RMS_PIN, "exact": proof["exact"]["bin"]}
    for name in rms.STAGES:
        authorized[f"old-{name}"] = proof["old"][name]["bin"]
        authorized[f"new-{name}"] = proof["images"][name]["bin"]
    authorized.update({name: image["bin"] for name, image in proof["simd"].items()})
    rms.require(all(authorized[name] == expected for name, expected in lowering.IMAGE_PINS.items()), "split pack build identity")
    images = {name: checked(args.build / f"{name}.bin", digest) for name, digest in authorized.items()}
    checked(args.native, args.native_sha256)
    return row, images


def setup(native, pd, images, inputs, shift, arms):
    sizes = (rms.ROW.size, rms.ROW.size, rms.ROW.size, lowering.scratch_bytes((1, 64)),
             rms.STATS_BYTES, rms.STATS_BYTES, rms.CODE_BYTES, rms.META_BYTES)
    guarded = tuple(View(pd, slot, 0, size + 2 * len(GUARD)) for slot, size in enumerate(sizes))
    views = tuple(View(pd, slot, len(GUARD), size) for slot, size in enumerate(sizes))
    for view, payload in zip(guarded, (*inputs, *(b"\xa5" * n for n in sizes[2:])), strict=True):
        native.allocate(pd, view.allocation, view.size)
        native.upload(view, GUARD + payload + GUARD)
    x, gamma, normal, peaks, old_stats, stats, codes, metadata = views
    symbols = ("k2rt_matrix_rms_scalar", "k2rt_hpc_rms_partial", "k2rt_hpc_rms_encode",
               "k2rt_hpc_rms_peak_partial", "k2rt_hpc_rms_peak_encode")
    signatures = (("f32",) * 3, ("f32", "u32"), ("f32", "f32", "u32", "i8", "i32"),
                  ("f32", "f32", "u32"), ("f32", "f32", "u32", "i8", "i32"))
    layouts = (("x", "gamma", "row"), ("x", "partial-records"), ("x", "gamma", "stats", "codes", "metadata"),
               ("x", "gamma", "stats"), ("x", "gamma", "stats", "codes", "metadata"))
    pointer_sets = ((x, gamma, normal), (x, old_stats), (x, gamma, old_stats, codes, metadata),
                    (x, gamma, stats), (x, gamma, stats, codes, metadata))
    scalars = ((1, rms.WIDTH), (), (), (), (shift,))
    launches = {}
    for name, symbol, kinds, layout, pointers, fields in zip(("rms", "old-partial", "old-encode", "new-partial", "new-encode"),
                                                            symbols, signatures, layouts, pointer_sets, scalars, strict=True):
        spec = kernel(symbol, symbol, kinds, layout, tuple(v.size for v in pointers), len(fields))
        launches[name] = Launch(pd, spec, (*pointers, *fields))
    launches["exact"] = Launch(pd, exact.PACK, (normal, codes, metadata, 1, 64, 5))
    for variant in ("scalar", "simd"):
        launches["peak"], launches[variant] = lowering.lower_pack(pd, normal, peaks, codes, metadata, (1, 64), native.extents,
                                                                 variant=variant)
    named = dict(A=("rms", "exact"), B=("rms", "peak", "scalar"), C=("rms", "peak", "simd"),
                 D=("old-partial", "old-encode"), E=("new-partial", "new-encode"))
    active = {stage for arm in arms for stage in named[arm]}
    for stage, task in launches.items():
        if stage not in active:
            continue
        check_launch(task, task.kernel, native.extents)
        raw = images[stage]
        native.bind(pd, task.kernel, {"pc": 0, "sha256": rms.digest(raw)}, raw, engine="cl")
    commands = {arm: (*[launches[stage] for stage in named[arm]], Wait(pd)) for arm in arms}
    for chain in commands.values():
        native.prevalidate(chain)
    return guarded, commands


def expected(arm, record):
    if arm == "A":
        return dict(norm=(2, record["norm_sha256"]))
    if arm in ("B", "C"):
        return dict(norm=(2, record["norm_sha256"]), peaks=(3, record["split_pack"]["peaks_sha256"]))
    if arm == "D":
        return dict(stats=(4, record["old_stats_sha256"]))
    return dict(stats=(5, record["stats_sha256"]))


def run(args):
    arms = args.arms
    rms.require(len(arms) >= 2 and len(arms) == len(set(arms)) and all(arm in TASKS for arm in arms), "RMS comparison arms")
    rms.require(args.case not in NEGATIVE or all(arm in "DE" for arm in arms) and not args.pairs,
                "only fused diagnosis for invalid RMS input")
    data = fixture(args.fixtures, args.case)
    record, images = qualify(args, data)
    grants = [row for row in json.loads(args.grants.read_bytes()) if row["pd"] == args.pd]
    rms.require(len(grants) == 1 and grants[0]["ordinal"] == args.pd, "one qualified RMS owner")
    args.out.mkdir()
    os.environ.update(K2RT_V04_ENABLE_SDNN="0", K2RT_V04_MIXED_ENGINES="0", K2RT_V04_RESIDENT_IMAGES="1")
    native = Native(args.native, replay=True, sdnn=False)
    samples, pairings = [], {a + "/" + b: {arms: [], arms[::-1]: []} for a, b in combinations(arms, 2)}
    try:
        native.open(grants)
        guarded, commands = setup(native, args.pd, images, data, args.shift, arms)
        for index in range(args.pairs + 1):
            order = arms if index < 2 or index % 2 else arms[::-1]
            elapsed = {}
            for arm in order:
                codes, metadata = record["ordered" if arm in "ABC" else "parallel"]
                wants = {**expected(arm, record), "codes": (6, codes), "metadata": (7, metadata)}
                for slot, _ in wants.values():
                    poison_body(native, guarded[slot])
                before = native.report()
                start = perf_counter_ns()
                native.execute(commands[arm])
                stop = perf_counter_ns()
                after = native.report()
                counts = counter_delta(before, after)
                rms.require(counts["launch_attempts"] == counts["launches"] == TASKS[arm] and counts["waits"] == 1
                            and not any(after[name] for name in BUSY) and all(counts[key] == 0 for key in
                                ("h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes", "code_d2h_bytes", "allocations",
                                 "releases", "bindings")), "RMS measured owner interval")
                hashes = {}
                for name, (slot, want) in wants.items():
                    result = read_guarded(native, guarded[slot])
                    hashes[name] = rms.digest(result)
                    rms.require(hashes[name] == want, f"RMS arm {arm} {name} differs from linked reference")
                    (args.out / f"round-{index:03}-{arm}-{name}.bin").write_bytes(result)
                elapsed[arm] = stop - start
                samples.append(dict(round=index, order=order, arm=arm, start_ns=start, elapsed_ns=elapsed[arm],
                                    counters=counts, sha256=hashes))
            if index:
                for pair, orders in pairings.items():
                    a, b = pair.split("/")
                    orders[order].append(elapsed[a] / elapsed[b])
        for view, payload in zip(guarded[:2], data, strict=True):
            rms.require(read_guarded(native, view) == payload, "RMS input or guard changed")
    finally:
        if native.session:
            rms.require(native.close() == 0 and not native.session, "RMS owner retirement")
    report = dict(event="hpc_rms_peak_pass", schema=1, arms=arms, case=args.case, pd=args.pd, shift=args.shift, mode=MODE,
                  physical_launches=(1 + args.pairs) * sum(TASKS[arm] for arm in arms), guards=True, sentinel_before_every_trial=True,
                  input_sha256=record["inputs"], provider_sha256=args.native_sha256, proof_sha256=args.proof_sha256,
                  image_sha256={name: rms.digest(raw) for name, raw in images.items()}, peak_states=record["states"],
                  unlike_ordered_codes=record["unlike_codes"], metrics=record["metrics"], samples=samples, ratios=pairings,
                  paired_medians={name: {order: median(values) for order, values in groups.items() if values}
                                  for name, groups in pairings.items()})
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}))


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("native", "grants", "build", "proof", "fixtures", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--native-sha256", required=True)
    parser.add_argument("--proof-sha256", required=True)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), required=True)
    parser.add_argument("--shift", type=int, choices=SHIFTS, default=3)
    parser.add_argument("--pairs", type=int, choices=(0, 4, 6, 20, 24, 32, 40), default=0)
    parser.add_argument("--arms", default="ABCDE")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
