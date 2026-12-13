# SPDX-License-Identifier: Apache-2.0
"""Compare original, tile-only and tile-plus-SIMD scans in one resident owner."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from compiler.v04.commands import Launch, View, Wait, check_launch
from runtime.native import Native, counter_delta
from tensor.kl1_hpc_split.run import BUSY, GUARD, MODE, checked, digest, kernel, poison_body, read_guarded
from tensor.kl1_hpc_split128.contract import CASES, compare, fixture, require
from tensor.kl1_hpc_split128_many.contract import scratch_span
from tensor.kl1_paged13.contract import fingerprint


ARMS = {"A": ("original", "k2rt_hpc_many_split"), "B": ("scalar", "k2rt_hpc_tile_scalar"),
        "C": ("simd", "k2rt_hpc_tile_simd")}
PAIRS = ("A/B", "A/C", "B/C")


def admit(args, shape, inputs, reference):
    proof = json.loads(checked(args.proof, args.proof_sha256))
    require(proof["schema"] == 1 and proof["rejected"] == {"scalar": 34, "simd": 34}
            and proof["source_sha256"] == digest(Path(__file__).with_name("tile.xpu").read_bytes()), "tile source proof gate")
    record, = [x for x in proof["cases"] if x["case"] == args.case and x["shape"] == list(shape.scalars)]
    require(tuple(record["input_sha256"]) == fingerprint(inputs) and record["reference_sha256"] == digest(reference),
            "tile input identity differs from linked replay")
    images = {name: checked(args.build / f"{name}.bin", identity["bin"]) for name, identity in
              {**proof["images"], "original": proof["original"], "merge": proof["merge"]}.items()}
    checked(args.native, args.native_sha256)
    return record, images


def setup(native, pd, shape, shift, inputs, images):
    sizes = (*shape.spans[:-1], *((scratch_span(shape, shift), shape.spans[-1]) * len(ARMS)))
    full = tuple(View(pd, i, 0, size + 2 * len(GUARD)) for i, size in enumerate(sizes))
    bodies = tuple(View(pd, view.allocation, len(GUARD), size) for view, size in zip(full, sizes, strict=True))
    for view, data in zip(full, (*inputs, *(b"\xa5" * size for size in sizes[4:])), strict=True):
        native.allocate(pd, view.allocation, view.size)
        native.upload(view, GUARD + data + GUARD)
    post = kernel("hpc_many_merge", "k2rt_hpc_many_merge", ("u32", "f32"), ("split-state128", "query-head128"),
                  sizes[4:6], 3)
    native.bind(pd, post, {"pc": 0, "sha256": digest(images["merge"])}, images["merge"], engine="cl")
    commands, outputs = {}, {}
    for slot, (arm, (name, symbol)) in enumerate(ARMS.items()):
        scratch, output = bodies[4 + slot * 2:6 + slot * 2]
        pre = kernel(symbol, symbol, ("f32", "f32", "f32", "u32", "u32"),
                     ("query-head128", "key-page16", "value-page16", "prefix-page-table", "split-state128"),
                     (*shape.spans[:-1], scratch.size), 7)
        native.bind(pd, pre, {"pc": 0, "sha256": digest(images[name])}, images[name], engine="cl")
        split = Launch(pd, pre, (*bodies[:4], scratch, *shape.scalars, shift))
        merge = Launch(pd, post, (scratch, output, shape.queries, shape.heads, shift))
        for launch in (split, merge):
            check_launch(launch, launch.kernel, native.extents)
        commands[arm] = (split, merge, Wait(pd))
        outputs[arm] = full[4 + slot * 2:6 + slot * 2]
        native.prevalidate(commands[arm])
    return full[:4], outputs, commands


def run(args):
    require(args.warm_pairs == 0 or args.warm_pairs >= 4, "tile timing requires complete counterbalanced rounds")
    shape, visible, inputs, reference = fixture(args.case, args.captures)
    record, images = admit(args, shape, inputs, reference)
    grants = [row for row in json.loads(args.grants.read_bytes()) if row["pd"] == args.pd]
    require(len(grants) == 1 and grants[0]["ordinal"] == args.pd, "one native tile owner")
    args.out.mkdir()
    os.environ.update(K2RT_V04_ENABLE_SDNN="0", K2RT_V04_MIXED_ENGINES="0", K2RT_V04_RESIDENT_IMAGES="1")
    native = Native(args.native, replay=True, sdnn=False)
    samples = []
    ratios = {pair: {"ABC": [], "CBA": []} for pair in PAIRS}
    try:
        native.open(grants)
        sources, results, commands = setup(native, args.pd, shape, record["shift"], inputs, images)
        for index in range(1 + args.warm_pairs):
            order = args.first if index < 2 or index % 2 else args.first[::-1]
            elapsed = {}
            for arm in order:
                scratch, output = results[arm]
                poison_body(native, scratch)
                poison_body(native, output)
                before = native.report()
                start = perf_counter_ns()
                native.execute(commands[arm])
                stop = perf_counter_ns()
                after = native.report()
                counts = counter_delta(before, after)
                require(counts["launch_attempts"] == counts["launches"] == 2 and counts["waits"] == 1
                        and not any(after[name] for name in BUSY) and all(counts[name] == 0 for name in
                            ("h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes", "code_d2h_bytes", "allocations",
                             "releases", "bindings")), "tile physical tasks or owner state")
                partial, value = read_guarded(native, scratch), read_guarded(native, output)
                hashes = dict(scratch=digest(partial), output=digest(value))
                require(hashes == {k: record[f"{k}_sha256"] for k in hashes}, f"tile {arm} differs from exact original bytes")
                for key, data in (("scratch", partial), ("output", value)):
                    (args.out / f"round-{index:03}-{arm}-{key}.bin").write_bytes(data)
                elapsed[arm] = stop - start
                samples.append(dict(round=index, order=order, arm=arm, start_ns=start, elapsed_ns=elapsed[arm],
                                    sha256=hashes, counters=counts, fp64=compare(shape, reference, value)))
            if index:
                for pair in PAIRS:
                    a, b = pair.split("/")
                    ratios[pair][order].append(elapsed[a] / elapsed[b])
        for source, value in zip(sources, inputs, strict=True):
            require(read_guarded(native, source) == value, "tile input payload or guard changed")
    finally:
        if native.session:
            require(native.close() == 0 and not native.session, "tile owner did not retire")
    report = dict(event="hpc_split128_tile_pass", schema=1, case=args.case, pd=args.pd, shape=shape.scalars, visible=visible,
                  shift=record["shift"], mode=MODE, physical_launches=6 * (1 + args.warm_pairs), guards=True,
                  sentinel_before_every_trial=True, provider_sha256=args.native_sha256, proof_sha256=args.proof_sha256,
                  input_sha256=fingerprint(inputs), reference_sha256=digest(reference),
                  image_sha256={key: digest(value) for key, value in images.items()}, samples=samples,
                  warm_ratios_by_order=ratios, median_paired_ratio_by_order={
                      pair: {key: median(values) for key, values in orders.items() if values} for pair, orders in ratios.items()})
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}))


def main():
    parser = ArgumentParser(description=__doc__)
    for item in ("native", "grants", "build", "proof", "out"):
        parser.add_argument("--" + item, type=Path, required=True)
    parser.add_argument("--captures", type=Path)
    parser.add_argument("--native-sha256", required=True)
    parser.add_argument("--proof-sha256", required=True)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), required=True)
    parser.add_argument("--warm-pairs", type=int, default=0)
    parser.add_argument("--first", choices=("ABC", "CBA"), default="ABC")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
