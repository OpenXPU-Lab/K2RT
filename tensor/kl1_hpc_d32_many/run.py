# SPDX-License-Identifier: Apache-2.0
"""Compare the confirmed D32 split count with compact 4–64 segment schedules."""

from argparse import ArgumentParser
from itertools import combinations
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from compiler.v04.commands import Launch, View, Wait, check_launch
from runtime.native import Native, counter_delta
from tensor.kl1_hpc_split.contract import CASES, compare_full, fixture, scratch_span as old_span
from tensor.kl1_hpc_split.run import BUSY, GUARD, MODE, checked, digest, kernel, poison_body, read_guarded, require
from tensor.kl1_paged13.contract import fingerprint

from .contract import SHIFTS, expand, scratch_span, source_digest


OFFSETS = dict(A=0, B=0, C=1, D=2, E=4)
SYMBOLS = {"old-split": "k2rt_hpc_split", "old-merge": "k2rt_hpc_merge", "split": "k2rt_hpc_d32_many_split",
           "merge": "k2rt_hpc_d32_many_merge"}


def qualify(args, shape, data, reference):
    proof = json.loads(checked(args.proof, args.proof_sha256))
    require(proof["schema"] == 1 and proof["source_sha256"] == source_digest() and proof["rejected"] == {"split": 36, "merge": 18},
            "compact D32 linked identity")
    row, = (item for item in proof["cases"] if item["case"] == args.case and item["scalars"] == list(shape.scalars))
    require(tuple(row["input_sha256"]) == fingerprint(data) and row["reference_sha256"] == digest(reference),
            "D32 input or oracle identity")
    identity = {**proof["images"], **{f"old-{name}": result for name, result in proof["original"].items()}}
    images = {key: checked(args.build / f"{key}.bin", identity[key]["bin"]) for key in SYMBOLS}
    checked(args.native, args.native_sha256)
    return row, images


def prepare(native, pd, shape, data, images, shifts):
    out_size = shape.spans[-1]
    sizes = [*shape.spans[:-1]]
    for arm, shift in shifts.items():
        extent = old_span(shape, shift) if arm == "A" else scratch_span(shape, shift)
        sizes.extend((extent, out_size))
    guarded = tuple(View(pd, i, 0, size + 2 * len(GUARD)) for i, size in enumerate(sizes))
    body = tuple(View(pd, i, len(GUARD), size) for i, size in enumerate(sizes))
    for view, payload in zip(guarded, (*data, *(b"\xa5" * size for size in sizes[4:])), strict=True):
        native.allocate(pd, view.allocation, view.size)
        native.upload(view, GUARD + payload + GUARD)
    images_bound = set()
    commands, results = {}, {}
    for index, (arm, shift) in enumerate(shifts.items()):
        scratch, y = body[4 + 2 * index:6 + 2 * index]
        if arm == "A":
            pre, post = "old-split", "old-merge"
        else:
            pre, post = "split", "merge"
        layout = "split-state32" if arm == "A" else "compact-state32"
        split = kernel(SYMBOLS[pre], SYMBOLS[pre], ("f32", "f32", "f32", "u32", "u32"),
                       ("query-head32", "key-page16", "value-page16", "prefix-page-table", layout),
                       (*shape.spans[:-1], scratch.size), 7)
        merge = kernel(SYMBOLS[post], SYMBOLS[post], ("u32", "f32"), (layout, "query-head32"), (scratch.size, y.size), 3)
        chain = (Launch(pd, split, (*body[:4], scratch, *shape.scalars, shift)),
                 Launch(pd, merge, (scratch, y, shape.queries, shape.heads, shift)), Wait(pd))
        for name, launch in zip((pre, post), chain[:2], strict=True):
            check_launch(launch, launch.kernel, native.extents)
            if name not in images_bound:
                raw = images[name]
                native.bind(pd, launch.kernel, {"pc": 0, "sha256": digest(raw)}, raw, engine="cl")
                images_bound.add(name)
        native.prevalidate(chain)
        commands[arm] = chain
        results[arm] = guarded[4 + 2 * index:6 + 2 * index]
    return guarded[:4], results, commands


def run(args):
    arms = args.arms
    require(len(arms) >= 2 and len(set(arms)) == len(arms) and all(arm in OFFSETS for arm in arms), "D32 compact arm set")
    case, inputs, reference = fixture(args.case, network=args.network)
    shape = case.shape
    record, images = qualify(args, shape, inputs, reference)
    shifts = {arm: record["baseline_shift"] + OFFSETS[arm] for arm in arms}
    require(all(shift in SHIFTS and (arm == "A" or str(shift) in record["candidates"]) for arm, shift in shifts.items()),
            "D32 requested segment count not proven")
    grants = [row for row in json.loads(args.grants.read_bytes()) if row["pd"] == args.pd]
    require(len(grants) == 1 and grants[0]["ordinal"] == args.pd, "one D32 compact owner")
    os.environ.update(K2RT_V04_ENABLE_SDNN="0", K2RT_V04_MIXED_ENGINES="0", K2RT_V04_RESIDENT_IMAGES="1")
    args.out.mkdir()
    native = Native(args.native, replay=True, sdnn=False)
    samples = []
    pairs = {a + "/" + b: {arms: [], arms[::-1]: []} for a, b in combinations(arms, 2)}
    try:
        native.open(grants)
        sources, results, commands = prepare(native, args.pd, shape, inputs, images, shifts)
        for index in range(args.pairs + 1):
            order = arms if index < 2 or index % 2 else arms[::-1]
            elapsed = {}
            for arm in order:
                for view in results[arm]:
                    poison_body(native, view)
                before = native.report()
                start = perf_counter_ns()
                native.execute(commands[arm])
                stop = perf_counter_ns()
                after = native.report()
                counts = counter_delta(before, after)
                require(counts["launch_attempts"] == counts["launches"] == 2 and counts["waits"] == 1
                        and not any(after[key] for key in BUSY) and all(counts[key] == 0 for key in
                            ("h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes", "code_d2h_bytes", "allocations",
                             "releases", "bindings")), "D32 compact timed device counters")
                shift = shifts[arm]
                expected = record["old"] if arm == "A" else record["candidates"][str(shift)]
                scratch, output = (read_guarded(native, view) for view in results[arm])
                hashes = dict(scratch=digest(scratch), output=digest(output))
                require(all(hashes[name] == expected[name + "_sha256"] for name in hashes), "D32 compact linked byte reference")
                if arm != "A" and shift == record["baseline_shift"]:
                    require(digest(expand(shape, shift, scratch)) == record["old"]["scratch_sha256"], "D32 expanded same-count scratch")
                for name, body in (("scratch", scratch), ("output", output)):
                    (args.out / f"round-{index:03}-{arm}-{name}.bin").write_bytes(body)
                elapsed[arm] = stop - start
                samples.append(dict(round=index, order=order, arm=arm, start_ns=start, elapsed_ns=elapsed[arm], counters=counts,
                                    sha256=hashes, metrics=compare_full(case, reference, output)))
            if index:
                for pair, groups in pairs.items():
                    a, b = pair.split("/")
                    groups[order].append(elapsed[a] / elapsed[b])
        for view, payload in zip(sources, inputs, strict=True):
            require(read_guarded(native, view) == payload, "D32 input or guard changed")
    finally:
        if native.session:
            require(native.close() == 0 and not native.session, "D32 compact owner retirement")
    report = dict(event="hpc_d32_many_pass", schema=1, case=args.case, pd=args.pd, shape=shape.scalars, arms=arms, shifts=shifts,
                  physical_launches=(1 + args.pairs) * 2 * len(arms), mode=MODE, guards=True, sentinel_before_every_trial=True,
                  image_sha256={name: digest(raw) for name, raw in images.items()}, input_sha256=fingerprint(inputs),
                  reference_sha256=digest(reference), provider_sha256=args.native_sha256, proof_sha256=args.proof_sha256,
                  samples=samples, ratios=pairs, paired_medians={key: {order: median(values) for order, values in group.items() if values}
                                                                for key, group in pairs.items()})
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}))


def main():
    parser = ArgumentParser(description=__doc__)
    for item in ("native", "grants", "build", "proof", "out"):
        parser.add_argument("--" + item, type=Path, required=True)
    parser.add_argument("--network", type=Path)
    parser.add_argument("--native-sha256", required=True)
    parser.add_argument("--proof-sha256", required=True)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), required=True)
    parser.add_argument("--pairs", type=int, choices=(0, 4, 6, 20, 24, 32, 40), default=0)
    parser.add_argument("--arms", default="ABCD")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
