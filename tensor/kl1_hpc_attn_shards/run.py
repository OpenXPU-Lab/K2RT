# SPDX-License-Identifier: Apache-2.0
"""Compare the previous exact D128 route with four or eight merge stripes."""

from argparse import ArgumentParser
from itertools import combinations
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from compiler.v04.commands import Launch, View, Wait, check_launch
from runtime.native import Native, counter_delta
from tensor.kl1_hpc_split.run import BUSY, GUARD, MODE, checked, digest, kernel, poison_body, read_guarded
from tensor.kl1_hpc_split128.contract import CASES, compare, fixture, require
from tensor.kl1_paged13.contract import fingerprint


from .contract import Layout, sources


ARMS = dict(A=0, B=2, C=3)
SYMBOLS = {"original-dot": "k2rt_hpc_dot_exact", "original-merge": "k2rt_hpc_merge_vector",
           "split": "k2rt_hpc_shards_split", "merge": "k2rt_hpc_shards_merge"}


def qualify(args, shape, data, reference):
    proof = json.loads(checked(args.proof, args.proof_sha256))
    require(proof["schema"] == 1 and proof["sources"] == sources()
            and proof["rejected"] == {"split": 38, "merge": 23}, "D128 striped source and negative-case identity")
    record, = (row for row in proof["cases"] if row["case"] == args.case and row["shape"] == list(shape.scalars))
    require(tuple(record["input_sha256"]) == fingerprint(data) and record["reference_sha256"] == digest(reference),
            "D128 striped input or reference changed")
    allowed = {**proof["images"], **{f"original-{name}": image for name, image in proof["baseline"].items()}}
    images = {name: checked(args.build / f"{name}.bin", allowed[name]["bin"]) for name in sorted(allowed)}
    checked(args.native, args.native_sha256)
    return record, images


def setup(native, pd, shape, shift, inputs, images, arms):
    sizes = (*shape.spans[:-1], Layout(shape.queries, shape.heads, shift, 2).size, shape.spans[-1])
    whole = tuple(View(pd, slot, 0, size + 2 * len(GUARD)) for slot, size in enumerate(sizes))
    views = tuple(View(pd, slot, len(GUARD), size) for slot, size in enumerate(sizes))
    for view, payload in zip(whole, (*inputs, *(b"\xa5" * size for size in sizes[4:])), strict=True):
        native.allocate(pd, view.allocation, view.size)
        native.upload(view, GUARD + payload + GUARD)
    specs = {}
    for name, binary in images.items():
        symbol = SYMBOLS[name]
        striped = not name.startswith("original-")
        layout = "stripe-state128" if striped else "split-state128"
        if name.endswith("merge"):
            spec = kernel(symbol, symbol, ("u32", "f32"), (layout, "query-head128"), sizes[4:], 3 + striped)
        else:
            spec = kernel(symbol, symbol, ("f32", "f32", "f32", "u32", "u32"),
                          ("query-head128", "key-page16", "value-page16", "prefix-page-table", layout), sizes[:5], 7 + striped)
        native.bind(pd, spec, {"pc": 0, "sha256": digest(binary)}, binary, engine="cl")
        specs[name] = spec
    chains = {}
    for arm in arms:
        stripe = ARMS[arm]
        first, last = ("split", "merge") if stripe else ("original-dot", "original-merge")
        fields = (shift, stripe) if stripe else (shift,)
        split = Launch(pd, specs[first], (*views[:5], *shape.scalars, *fields))
        merge = Launch(pd, specs[last], (*views[4:], shape.queries, shape.heads, *fields))
        for launch in (split, merge):
            check_launch(launch, launch.kernel, native.extents)
        chains[arm] = (split, merge, Wait(pd))
        native.prevalidate(chains[arm])
    return whole, chains


def run(args):
    arms = args.arms
    require(len(arms) >= 2 and len(set(arms)) == len(arms) and all(arm in ARMS for arm in arms), "D128 striped arm set")
    shape, visible, inputs, reference = fixture(args.case, args.captures)
    record, images = qualify(args, shape, inputs, reference)
    grants = [row for row in json.loads(args.grants.read_bytes()) if row["pd"] == args.pd]
    require(len(grants) == 1 and grants[0]["ordinal"] == args.pd, "isolated D128 striped owner")
    os.environ.update(K2RT_V04_ENABLE_SDNN="0", K2RT_V04_MIXED_ENGINES="0", K2RT_V04_RESIDENT_IMAGES="1")
    args.out.mkdir()
    native = Native(args.native, replay=True, sdnn=False)
    samples, ratios = [], {a + "/" + b: {arms: [], arms[::-1]: []} for a, b in combinations(arms, 2)}
    try:
        native.open(grants)
        whole, chains = setup(native, args.pd, shape, record["shift"], inputs, images, arms)
        for index in range(args.pairs + 1):
            order = arms if index < 2 or index % 2 else arms[::-1]
            elapsed = {}
            for arm in order:
                for view in whole[4:]:
                    poison_body(native, view)
                before = native.report()
                start = perf_counter_ns()
                native.execute(chains[arm])
                stop = perf_counter_ns()
                after = native.report()
                counts = counter_delta(before, after)
                require(counts["launch_attempts"] == counts["launches"] == 2 and counts["waits"] == 1
                        and not any(after[key] for key in BUSY) and all(counts[key] == 0 for key in
                            ("h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes", "code_d2h_bytes", "allocations",
                             "releases", "bindings")), "D128 striped device counters")
                stripe = ARMS[arm]
                wanted_scratch = record["layouts"][str(stripe)]["scratch_sha256"] if stripe else record["scratch_sha256"]
                wanted = dict(scratch=wanted_scratch, output=record["output_sha256"])
                hashes = {}
                for name, view in zip(("scratch", "output"), whole[4:], strict=True):
                    data = read_guarded(native, view)
                    hashes[name] = digest(data)
                    require(hashes[name] == wanted[name], f"D128 striped arm {arm} {name} bytes")
                    if stripe and name == "scratch":
                        layout = Layout(shape.queries, shape.heads, record["shift"], stripe)
                        require(digest(layout.ordered_state(data)) == record["scratch_sha256"], "striped readback ordered segment bytes")
                    (args.out / f"round-{index:03}-{arm}-{name}.bin").write_bytes(data)
                elapsed[arm] = stop - start
                samples.append(dict(round=index, arm=arm, order=order, start_ns=start, elapsed_ns=elapsed[arm], sha256=hashes,
                                    counters=counts, metrics=compare(shape, reference, data)))
            if index:
                for pair, groups in ratios.items():
                    a, b = pair.split("/")
                    groups[order].append(elapsed[a] / elapsed[b])
        for view, payload in zip(whole[:4], inputs, strict=True):
            require(read_guarded(native, view) == payload, "guarded D128 input changed")
    finally:
        if native.session:
            require(native.close() == 0 and not native.session, "D128 striped owner retirement")
    report = dict(event="hpc_attn_shards_pass", schema=1, case=args.case, pd=args.pd, shape=shape.scalars, visible=visible,
                  shift=record["shift"], arms=arms, physical_launches=(1 + args.pairs) * 2 * len(arms), mode=MODE,
                  image_sha256={name: digest(binary) for name, binary in images.items()}, input_sha256=fingerprint(inputs),
                  reference_sha256=digest(reference), provider_sha256=args.native_sha256, proof_sha256=args.proof_sha256,
                  guards=True, sentinel_before_every_trial=True, samples=samples, ratios=ratios,
                  paired_medians={p: {key: median(v) for key, v in groups.items() if v} for p, groups in ratios.items()})
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}))


def main():
    parser = ArgumentParser(description=__doc__)
    for item in ("native", "grants", "build", "proof", "out"):
        parser.add_argument("--" + item, type=Path, required=True)
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--native-sha256", required=True)
    parser.add_argument("--proof-sha256", required=True)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), required=True)
    parser.add_argument("--pairs", type=int, choices=(0, 4, 6, 20, 24, 32, 40), default=0)
    parser.add_argument("--arms", default="ABC")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
