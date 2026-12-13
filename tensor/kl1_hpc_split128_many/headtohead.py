# SPDX-License-Identifier: Apache-2.0
"""Compare the existing and compact D128 split graphs in one owner and process."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from compiler.v04.commands import Launch, View, Wait, check_launch
from runtime.native import Native, counter_delta
from tensor.kl1_hpc_split.run import BUSY, GUARD, MODE, checked, kernel, poison_body, read_guarded
from tensor.kl1_hpc_split128.contract import CAPTURES, compare, fixture, require, scratch_span as original_scratch
from tensor.kl1_hpc_split128.proof import digest, inspect_scratch as inspect_original, source_digest as original_source
from tensor.kl1_paged13.contract import fingerprint

from .contract import SHIFTS, STAGES, inspect_scratch, scratch_span, source_digest, splits_for


def admit(args, shape, source, expected):
    require(args.previous_shift == (3 if shape.heads == 1 else 2), "qualified D128 prior split count")
    arms = (("A", args.previous_proof, args.previous_proof_sha256, args.previous_build, args.previous_shift, original_source()),
            ("B", args.proof, args.proof_sha256, args.build, args.shift, source_digest()))
    records, images = {}, {}
    for arm, path, sha, build, shift, source_sha in arms:
        proof = json.loads(checked(path, sha))
        require(proof.get("schema") == 1 and proof.get("source_sha256") == source_sha, "D128 linked source gate")
        selected = [r for r in proof["cases"] if r["case"] == args.case and r["shift"] == shift
                    and tuple(r["shape"]) == shape.scalars]
        require(len(selected) == 1 and tuple(selected[0]["input_sha256"]) == fingerprint(source)
                and selected[0]["reference_sha256"] == digest(expected), "D128 paired proof requires the identical input")
        records[arm] = selected[0]
        images[arm] = {name: checked(build / "a" / f"{name}.bin", proof["images"][name]["bin"]) for name in STAGES}
    checked(args.native, args.native_sha256)
    return records, images


def prepare(native, pd, shape, payloads, images, prior_shift, candidate_shift):
    original = original_scratch(shape, prior_shift)
    compact = scratch_span(shape, candidate_shift)
    sizes = (*shape.spans[:-1], original, shape.spans[-1], compact, shape.spans[-1])
    full = tuple(View(pd, slot, 0, size + 2 * len(GUARD)) for slot, size in enumerate(sizes))
    views = tuple(View(pd, v.allocation, len(GUARD), size) for v, size in zip(full, sizes, strict=True))
    for view, data in zip(full, (*payloads, *(b"\xA5" * size for size in sizes[4:])), strict=True):
        native.allocate(view.owner, view.allocation, view.size)
        native.upload(view, GUARD + data + GUARD)
    commands = {}
    inputs = views[:4]
    formats, layouts = ("f32", "f32", "f32", "u32"), ("query-head128", "key-page16", "value-page16", "prefix-page-table")
    for arm, entry, shift, tmp, out in (("A", "hpc_wide", prior_shift, views[4], views[5]),
                                         ("B", "hpc_many", candidate_shift, views[6], views[7])):
        pre = kernel(f"{entry}_split", f"k2rt_{entry}_split", (*formats, "u32"), (*layouts, "split-state128"),
                     (*shape.spans[:-1], tmp.size), 7)
        post = kernel(f"{entry}_merge", f"k2rt_{entry}_merge", ("u32", "f32"), ("split-state128", "query-head128"),
                      (tmp.size, out.size), 3)
        for name, spec in zip(STAGES, (pre, post), strict=True):
            raw = images[arm][name]
            native.bind(pd, spec, {"pc": 0, "sha256": digest(raw)}, raw, engine="cl")
        split = Launch(pd, pre, (*inputs, tmp, *shape.scalars, shift))
        merge = Launch(pd, post, (tmp, out, shape.queries, shape.heads, shift))
        check_launch(split, pre, native.extents)
        check_launch(merge, post, native.extents)
        commands[arm] = (split, merge, Wait(pd))
        native.prevalidate(commands[arm])
    return full, commands


def run(args):
    require(args.warm_pairs >= 4, "D128 head-to-head requires at least four warm pairs")
    shape, lengths, data, expected = fixture(args.case, args.captures)
    records, images = admit(args, shape, data, expected)
    grants = [grant for grant in json.loads(args.grants.read_bytes()) if grant["pd"] == args.pd]
    require(len(grants) == 1 and grants[0]["ordinal"] == args.pd, "one isolated D128 owner")
    args.out.mkdir()
    (args.out / "reference.f32").write_bytes(expected)
    os.environ.update(K2RT_V04_ENABLE_SDNN="0", K2RT_V04_MIXED_ENGINES="0", K2RT_V04_RESIDENT_IMAGES="1")
    native = Native(args.native, replay=True, sdnn=False)
    raw_rows, ratios, partials = [], {"AB": [], "BA": []}, {}
    try:
        native.open(grants)
        full, commands = prepare(native, args.pd, shape, data, images, args.previous_shift, args.shift)
        for pair in range(args.warm_pairs + 1):
            order = args.first if pair < 2 or pair % 2 else args.first[::-1]
            elapsed = {}
            for arm in order:
                start_of_views = 4 if arm == "A" else 6
                scratch, output = full[start_of_views:start_of_views + 2]
                poison_body(native, output)
                poison_body(native, scratch)
                before = native.report()
                start = perf_counter_ns()
                native.execute(commands[arm])
                stop = perf_counter_ns()
                after = native.report()
                graph = counter_delta(before, after)
                require(graph["launch_attempts"] == graph["launches"] == 2 and graph["waits"] == 1
                        and all(graph[name] == 0 for name in ("h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes",
                                                             "code_d2h_bytes", "allocations", "releases", "bindings"))
                        and not any(after[name] for name in BUSY), "D128 head-to-head counters or owner state")
                result = read_guarded(native, output)
                filename = f"pair-{pair:03}-{arm}.f32"
                (args.out / filename).write_bytes(result)
                record = records[arm]
                require(digest(result) == record["output_sha256"], f"D128 arm {arm} mismatch to its linked replay")
                if pair == 0:
                    partial = read_guarded(native, scratch)
                    (args.out / f"scratch-{arm}.bin").write_bytes(partial)
                    require(digest(partial) == record["scratch_sha256"], f"D128 arm {arm} scratch mismatch")
                    partials[arm] = (inspect_original(shape, args.previous_shift, data, partial) if arm == "A"
                                     else inspect_scratch(shape, args.shift, data, partial))
                elapsed[arm] = stop - start
                raw_rows.append(dict(pair=pair, order=order, arm=arm, file=filename, start_ns=start, elapsed_ns=stop - start,
                                     counters=graph, sha256=digest(result), metrics=compare(shape, expected, result)))
            if pair:
                ratios[order].append(elapsed["A"] / elapsed["B"])
        for view, stored in zip(full[:4], data, strict=True):
            require(read_guarded(native, view) == stored, "D128 head-to-head input or guard changed")
        for view in (full[4], full[6]):
            read_guarded(native, view)
    finally:
        if native.session:
            require(native.close() == 0 and not native.session, "D128 owner retirement")
    report = dict(event="hpc_split128_headtohead_pass", schema=1, run_id=args.out.name, pd=args.pd, case=args.case,
                  shape=shape.scalars, visible=lengths, splits={"A": 1 << args.previous_shift, "B": splits_for(args.shift)},
                  mode=MODE, physical_launches=4 * (args.warm_pairs + 1), sentinel_before_every_trial=True, guards=True,
                  input_sha256=fingerprint(data), reference_sha256=digest(expected), provider_sha256=args.native_sha256,
                  proof_sha256={"A": args.previous_proof_sha256, "B": args.proof_sha256}, image_sha256={
                      arm: {name: digest(raw) for name, raw in blobs.items()} for arm, blobs in images.items()},
                  samples=raw_rows, state_counts=partials, warm_ratios_by_order=ratios,
                  median_paired_ratio_by_order={order: median(values) for order, values in ratios.items()})
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}))


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("native", "grants", "build", "proof", "out", "captures", "previous-build", "previous-proof"):
        parser.add_argument("--" + option, type=Path, required=True)
    for option in ("native-sha256", "proof-sha256", "previous-proof-sha256"):
        parser.add_argument("--" + option, required=True)
    parser.add_argument("--case", choices=CAPTURES, required=True)
    parser.add_argument("--shift", type=int, choices=SHIFTS, required=True)
    parser.add_argument("--previous-shift", type=int, choices=(2, 3), required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), required=True)
    parser.add_argument("--warm-pairs", type=int, default=4)
    parser.add_argument("--first", choices=("AB", "BA"), default="AB")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
