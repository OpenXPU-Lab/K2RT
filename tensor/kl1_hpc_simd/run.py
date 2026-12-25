# SPDX-License-Identifier: Apache-2.0
"""Compare resident one-launch exact, partitioned scalar and partitioned SIMD pack."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from compiler.v04.commands import Launch, View, Wait, check_launch
from runtime.native import Native, counter_delta
from tensor.kl1_hpc_exact.contract import PACK, pack_spans
from tensor.kl1_hpc_split.run import BUSY, GUARD, MODE, checked, kernel, poison_body, read_guarded

from .contract import EXACT, STAGES, digest, reference, require, source_digest, spans


def qualify(args, raw):
    cert = json.loads(checked(args.proof, args.proof_sha256))
    require(cert["schema"] == 1 and cert["source_sha256"] == source_digest() and cert["baseline_sha256"] == EXACT,
            "SIMD source or exact control identity")
    data = [record for record in cert["cases"] if record["label"] == args.case and tuple(record["params"]) == tuple(args.shape)]
    require(len(data) == 1 and data[0]["input_sha256"] == digest(raw), "SIMD case was not admitted")
    packed = reference(raw, tuple(args.shape))
    expected = (data[0]["peaks_sha256"], data[0]["codes_sha256"], data[0]["meta_sha256"])
    require(tuple(map(digest, packed)) == expected, "independent exact pack digest drift")
    images = {name: checked(args.build / "a" / f"{name}.bin", cert["images"][name]["bin"]) for name in STAGES}
    images["old"] = checked(args.baseline, EXACT)
    checked(args.native, args.native_sha256)
    return packed, images


def prepare(native, pd, params, baseline_shift, raw, images):
    m, groups, peak_shift, _ = params
    size, part, codes, meta = spans(params)
    require(pack_spans((m, groups, baseline_shift)) == (size, codes, meta), "baseline extent differs")
    sizes = (size, part, codes, meta, part, codes, meta, codes, meta)
    whole = tuple(View(pd, slot, 0, extent + 2 * len(GUARD)) for slot, extent in enumerate(sizes))
    views = tuple(View(pd, body.allocation, len(GUARD), extent) for body, extent in zip(whole, sizes, strict=True))
    for bounds, data in zip(whole, (raw, *(b"\xA5" * extent for extent in sizes[1:])), strict=True):
        native.allocate(bounds.owner, bounds.allocation, bounds.size)
        native.upload(bounds, GUARD + data + GUARD)
    x, scalar_p, scalar_codes, scalar_meta, simd_p, simd_codes, simd_meta, old_codes, old_meta = views
    peak = kernel("hpc_simd_peak", "k2rt_hpc_simd_peak", ("f32", "u32"), ("row-slice", "partial-peaks"), (size, part), 3)
    exact = Launch(pd, PACK, (x, old_codes, old_meta, m, groups, baseline_shift))
    native.bind(pd, PACK, {"pc": 0, "sha256": digest(images["old"])}, images["old"], engine="cl")
    native.bind(pd, peak, {"pc": 0, "sha256": digest(images["peak"])}, images["peak"], engine="cl")
    chains = {"A": (exact, Wait(pd))}
    for arm, name, symbol, scratch, output, state in (
        ("B", "scalar", "k2rt_hpc_simd_scalar", scalar_p, scalar_codes, scalar_meta),
        ("C", "simd", "k2rt_hpc_simd_pack", simd_p, simd_codes, simd_meta),
    ):
        encode = kernel(symbol, symbol, ("f32", "u32", "a8", "i32"), ("row-slice", "partial-peaks", "codes", "metadata"),
                        (size, part, codes, meta), 4)
        native.bind(pd, encode, {"pc": 0, "sha256": digest(images[name])}, images[name], engine="cl")
        chains[arm] = (Launch(pd, peak, (x, scratch, m, groups, peak_shift)),
                       Launch(pd, encode, (x, scratch, output, state, *params)), Wait(pd))
    for chain in chains.values():
        for launch in chain[:-1]:
            check_launch(launch, launch.kernel, native.extents)
        native.prevalidate(chain)
    results = dict(A=whole[7:9], B=whole[1:4], C=whole[4:7])
    return whole[0], results, chains


def run(args):
    require(args.warm_pairs == 0 or args.warm_pairs >= 4, "SIMD timing requires at least four complete rounds")
    raw = args.input.read_bytes()
    expected, images = qualify(args, raw)
    grants = [grant for grant in json.loads(args.grants.read_bytes()) if grant["pd"] == args.pd]
    require(len(grants) == 1 and grants[0]["ordinal"] == args.pd, "one SIMD benchmark owner")
    args.out.mkdir()
    os.environ.update(K2RT_V04_ENABLE_SDNN="0", K2RT_V04_MIXED_ENGINES="0", K2RT_V04_RESIDENT_IMAGES="1")
    native = Native(args.native, replay=True, sdnn=False)
    samples = []
    ratios = {key: {"ABC": [], "CBA": []} for key in ("A/B", "A/C", "B/C")}
    try:
        native.open(grants)
        source, outputs, chains = prepare(native, args.pd, tuple(args.shape), args.baseline_shift, raw, images)
        for pair in range(args.warm_pairs + 1):
            order = args.first if pair < 2 or pair % 2 else args.first[::-1]
            elapsed = {}
            for arm in order:
                for view in outputs[arm]:
                    poison_body(native, view)
                before = native.report()
                start = perf_counter_ns()
                native.execute(chains[arm])
                stop = perf_counter_ns()
                after = native.report()
                counts = counter_delta(before, after)
                tasks = len(chains[arm]) - 1
                require(counts["launch_attempts"] == counts["launches"] == tasks and counts["waits"] == 1
                        and not any(after[name] for name in BUSY)
                        and all(counts[name] == 0 for name in ("h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes",
                                                              "code_d2h_bytes", "allocations", "releases", "bindings")),
                        "SIMD timed owner counters")
                hashes = {}
                keys = ("codes", "meta") if arm == "A" else ("peak", "codes", "meta")
                for name, view, wanted in zip(keys, outputs[arm], expected[-len(keys):], strict=True):
                    payload = read_guarded(native, view)
                    file = args.out / f"round-{pair:03}-{arm}-{name}.bin"
                    file.write_bytes(payload)
                    hashes[name] = digest(payload)
                    require(payload == wanted, f"SIMD arm {arm} {name} bytes differ from exact oracle")
                elapsed[arm] = stop - start
                samples.append(dict(round=pair, order=order, arm=arm, start_ns=start, elapsed_ns=stop - start,
                                    sha256=hashes, counters=counts))
            if pair:
                for key, values in ratios.items():
                    numerator, denominator = key.split("/")
                    values[order].append(elapsed[numerator] / elapsed[denominator])
        require(read_guarded(native, source) == raw, "SIMD source payload changed")
    finally:
        if native.session:
            require(native.close() == 0 and not native.session, "SIMD runtime owner did not retire")
    report = dict(event="hpc_simd_pass", schema=1, run_id=args.out.name, case=args.case, pd=args.pd, shape=args.shape,
                  baseline_shift=args.baseline_shift, sentinel_before_every_trial=True, guards=True, mode=MODE,
                  provider_sha256=args.native_sha256, proof_sha256=args.proof_sha256, input_sha256=digest(raw),
                  image_sha256={k: digest(v) for k, v in images.items()}, physical_launches=5 * (1 + args.warm_pairs),
                  samples=samples, warm_ratios_by_order=ratios, median_paired_ratio_by_order={
                      arm: {key: median(values) for key, values in order.items() if values} for arm, order in ratios.items()})
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}))


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("native", "grants", "build", "baseline", "proof", "input", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--native-sha256", required=True)
    parser.add_argument("--proof-sha256", required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--shape", type=int, nargs=4, required=True)
    parser.add_argument("--baseline-shift", type=int, required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), required=True)
    parser.add_argument("--warm-pairs", type=int, default=0)
    parser.add_argument("--first", choices=("ABC", "CBA"), default="ABC")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
