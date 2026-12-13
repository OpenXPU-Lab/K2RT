# SPDX-License-Identifier: Apache-2.0
"""Compare compact D128 many-split attention with the same one-worker baseline."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from compiler.v04.commands import Launch, View, Wait, check_launch, overlaps
from runtime.native import Native, counter_delta
from tensor.kl1_hpc_split.run import BUSY, GUARD, MODE, checked, kernel, poison_body, read_guarded
from tensor.kl1_paged13.contract import fingerprint

from tensor.kl1_hpc_split128.contract import CASES, compare, fixture, require
from tensor.kl1_hpc_split128.proof import digest

from .contract import SHIFTS, STAGES, inspect_scratch, scratch_span, source_digest, splits_for


def admission(args, shape, data, expected):
    proof = json.loads(checked(args.proof, args.proof_sha256))
    require(proof.get("schema") == 1 and proof.get("source_sha256") == source_digest()
            and proof.get("rejected") == {"split": 35, "merge": 17}, "D128 linked proof identity")
    records = [r for r in proof["cases"] if r["case"] == args.case and r["shift"] == args.shift
               and tuple(r["shape"]) == shape.scalars]
    require(len(records) == 1, "D128 case and split count lack linked proof")
    record = records[0]
    require(tuple(record["input_sha256"]) == fingerprint(data) and record["reference_sha256"] == digest(expected),
            "D128 fixture data differs from proof")
    images = {name: checked(args.build / "a" / f"{name}.bin", proof["images"][name]["bin"]) for name in STAGES}
    images["base"] = checked(args.baseline, proof["baseline"]["bin"])
    checked(args.native, args.native_sha256)
    return record, images


def prepare(native, pd, shape, images, payloads, shift):
    scratch = scratch_span(shape, shift)
    spans = (*shape.spans, scratch, shape.spans[-1])
    guarded = tuple(View(pd, slot, 0, span + 2 * len(GUARD)) for slot, span in enumerate(spans))
    views = tuple(View(pd, full.allocation, len(GUARD), span) for full, span in zip(guarded, spans, strict=True))
    require(not any(overlaps(left, right) for i, left in enumerate(views) for right in views[i + 1:]),
            "overlapping D128 views")
    for view, payload in zip(guarded, (*payloads, *(b"\xA5" * span for span in spans[4:])), strict=True):
        native.allocate(view.owner, view.allocation, view.size)
        native.upload(view, GUARD + payload + GUARD)
    q, k, v, meta, base_y, tmp, split_y = views
    sources = ("f32", "f32", "f32", "u32")
    layouts = ("query-head128", "key-page16", "value-page16", "prefix-page-table")
    baseline = kernel("hpc_wide_base", "k2rt_hpc_wide_base", (*sources, "f32"), (*layouts, "query-head128"),
                      shape.spans, 6)
    split = kernel("hpc_many_split", "k2rt_hpc_many_split", (*sources, "u32"), (*layouts, "split-state128"),
                   (*shape.spans[:-1], scratch), 7)
    merge = kernel("hpc_many_merge", "k2rt_hpc_many_merge", ("u32", "f32"), ("split-state128", "query-head128"),
                   (scratch, shape.spans[-1]), 3)
    base_launch = Launch(pd, baseline, (q, k, v, meta, base_y, *shape.scalars))
    split_launch = Launch(pd, split, (q, k, v, meta, tmp, *shape.scalars, shift))
    merge_launch = Launch(pd, merge, (tmp, split_y, shape.queries, shape.heads, shift))
    for name, launch in zip(("base", *STAGES), (base_launch, split_launch, merge_launch), strict=True):
        check_launch(launch, launch.kernel, native.extents)
        native.bind(pd, launch.kernel, {"pc": 0, "sha256": digest(images[name])}, images[name], engine="cl")
    chains = {"A": (base_launch, Wait(pd)), "B": (split_launch, merge_launch, Wait(pd))}
    for chain in chains.values():
        native.prevalidate(chain)
    return guarded, chains


def run(args):
    require(args.warm_pairs == 0 or args.warm_pairs >= 4, "performance needs at least four warm pairs")
    shape, lengths, data, expected = fixture(args.case, args.captures)
    record, images = admission(args, shape, data, expected)
    grants = [grant for grant in json.loads(args.grants.read_bytes()) if grant["pd"] == args.pd]
    require(len(grants) == 1 and grants[0]["ordinal"] == args.pd, "one verified PD grant required")
    args.out.mkdir()
    (args.out / "reference.f32").write_bytes(expected)
    os.environ.update(K2RT_V04_ENABLE_SDNN="0", K2RT_V04_MIXED_ENGINES="0", K2RT_V04_RESIDENT_IMAGES="1")
    native = Native(args.native, replay=True, sdnn=False)
    samples, by_order = [], {"AB": [], "BA": []}
    states = None
    try:
        native.open(grants)
        guarded, chains = prepare(native, args.pd, shape, images, data, args.shift)
        for pair in range(args.warm_pairs + 1):
            order = args.first if pair < 2 or pair % 2 else args.first[::-1]
            runtimes = {}
            for arm in order:
                reference_key = "base_sha256" if arm == "A" else "output_sha256"
                y = guarded[4 if arm == "A" else 6]
                poison_body(native, y)
                if arm == "B":
                    poison_body(native, guarded[5])
                before = native.report()
                start = perf_counter_ns()
                native.execute(chains[arm])
                end = perf_counter_ns()
                after = native.report()
                delta = counter_delta(before, after)
                launches = 1 if arm == "A" else 2
                counts = dict(launch_attempts=launches, launches=launches, waits=1, h2d_bytes=0, d2h_bytes=0,
                              copy_bytes=0, code_h2d_bytes=0, code_d2h_bytes=0, allocations=0, releases=0, bindings=0)
                require(all(delta[name] == count for name, count in counts.items()) and not any(after[name] for name in BUSY),
                        "D128 graph counters or owner state mismatch")
                output = read_guarded(native, y)
                name = f"pair-{pair:03}-{arm}.f32"
                (args.out / name).write_bytes(output)
                require(digest(output) == record[reference_key], f"D128 arm {arm} output differs from linked replay")
                if pair == 0 and arm == "B":
                    scratch = read_guarded(native, guarded[5])
                    (args.out / "scratch.bin").write_bytes(scratch)
                    require(digest(scratch) == record["scratch_sha256"], "D128 scratch differs from linked replay")
                    states = inspect_scratch(shape, args.shift, data, scratch)
                runtimes[arm] = end - start
                samples.append(dict(pair=pair, order=order, arm=arm, file=name, start_ns=start, elapsed_ns=end - start,
                                    counters=delta, sha256=digest(output), metrics=compare(shape, expected, output)))
            if pair:
                by_order[order].append(runtimes["A"] / runtimes["B"])
        for view, expected_input in zip(guarded[:4], data, strict=True):
            require(read_guarded(native, view) == expected_input, "D128 read-only input was changed")
        read_guarded(native, guarded[5])
    finally:
        if native.session:
            require(native.close() == 0 and not native.session, "D128 owner not released")
    report = dict(event="hpc_split128_many_pass", schema=1, run_id=args.out.name, pd=args.pd, case=args.case,
                  shape=shape.scalars, visible=lengths, splits=splits_for(args.shift), scratch_bytes=scratch_span(shape, args.shift),
                  mode=MODE, physical_launches=3 * (args.warm_pairs + 1), sentinel_before_every_trial=True,
                  input_sha256=fingerprint(data), reference_sha256=digest(expected), guards=True,
                  provider_sha256=args.native_sha256, proof_sha256=args.proof_sha256, image_sha256={
                      name: digest(payload) for name, payload in images.items()}, state_counts=states,
                  samples=samples, warm_ratios_by_order=by_order,
                  median_paired_ratio_by_order={key: median(values) for key, values in by_order.items() if values})
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}))


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("native", "grants", "build", "proof", "baseline", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--native-sha256", required=True)
    parser.add_argument("--proof-sha256", required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), required=True)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--shift", type=int, choices=SHIFTS, required=True)
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--warm-pairs", type=int, default=0)
    parser.add_argument("--first", choices=("AB", "BA"), default="AB")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
