# SPDX-License-Identifier: Apache-2.0
"""A resident, paired RMSNorm and Stream16-code benchmark on one owner."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from compiler.v04.commands import Launch, View, Wait, check_launch
from compiler.v04.stream16 import PACK
from runtime.native import Native, counter_delta
from tensor.kl1_hpc_split.run import BUSY, GUARD, MODE, checked, kernel, poison_body, read_guarded

from .contract import (CASES, CODE_BYTES, META_BYTES, PACK_PIN, RMS_PIN, ROW, ROWS, STAGES, STATS_BYTES, WIDTH,
                       digest, fixture, require, source_digest)


NEGATIVE = ("gamma-nan", "input-nan", "overflow", "total-overflow")


def qualify(args, inputs):
    proof = json.loads(checked(args.proof, args.proof_sha256))
    require(proof.get("schema") == 1 and proof.get("source_sha256") == source_digest()
            and proof.get("reference_images") == {"rms": RMS_PIN, "pack": PACK_PIN}
            and proof.get("bias_rounding_probes") == 391650
            and proof.get("rejected") == {"partial": 10, "encode": 22}, "RMS source and linked proof identity")
    selected = [record for record in proof["cases"] if record["case"] == args.case]
    require(len(selected) == 1 and selected[0]["inputs"] == list(map(digest, inputs)), "RMS source input bytes")
    images = {name: checked(args.build / "a" / f"{name}.bin", proof["images"][name]["bin"]) for name in STAGES}
    images.update(rms=checked(args.rms_baseline, RMS_PIN), pack=checked(args.pack_baseline, PACK_PIN))
    checked(args.native, args.native_sha256)
    return selected[0], images


def prepare(native, pd, inputs, images, negative):
    dimensions = (ROW.size, ROW.size, ROW.size, STATS_BYTES, CODE_BYTES, META_BYTES, CODE_BYTES, META_BYTES)
    whole = tuple(View(pd, index, 0, span + 2 * len(GUARD)) for index, span in enumerate(dimensions))
    views = tuple(View(pd, full.allocation, len(GUARD), span) for full, span in zip(whole, dimensions, strict=True))
    for view, payload in zip(whole, (*inputs, *(b"\xA5" * n for n in dimensions[2:])), strict=True):
        native.allocate(view.owner, view.allocation, view.size)
        native.upload(view, GUARD + payload + GUARD)
    x, gamma, normalized, partials, base_codes, base_meta, candidate_codes, candidate_meta = views
    baseline = kernel("scalar_rms", "k2rt_matrix_rms_scalar", ("f32", "f32", "f32"), ("x", "gamma", "row"),
                      (ROW.size,) * 3, 2)
    partial = kernel("hpc_rms_partial", "k2rt_hpc_rms_partial", ("f32", "u32"), ("x", "partial-records"),
                     (ROW.size, STATS_BYTES), 0)
    encode = kernel("hpc_rms_encode", "k2rt_hpc_rms_encode", ("f32", "f32", "u32", "i8", "i32"),
                    ("x", "gamma", "partials", "stream16-codes", "stream16-metadata"),
                    (ROW.size, ROW.size, STATS_BYTES, CODE_BYTES, META_BYTES), 0)
    arms = {
        "A": (("rms", Launch(pd, baseline, (x, gamma, normalized, 1, WIDTH))),
              ("pack", Launch(pd, PACK, (normalized, base_codes, base_meta, ROWS)))),
        "B": (("partial", Launch(pd, partial, (x, partials))),
              ("encode", Launch(pd, encode, (x, gamma, partials, candidate_codes, candidate_meta)))),
    }
    if negative:
        del arms["A"]
    chains = {}
    for arm, launches in arms.items():
        for name, launch in launches:
            check_launch(launch, launch.kernel, native.extents)
            native.bind(pd, launch.kernel, {"pc": 0, "sha256": digest(images[name])}, images[name], engine="cl")
        chains[arm] = (*[command for _, command in launches], Wait(pd))
        native.prevalidate(chains[arm])
    return whole, chains


def run(args):
    negative = args.case in NEGATIVE
    require(args.warm_pairs == 0 or not negative and args.warm_pairs >= 4, "RMS diagnostic or paired performance schedule")
    inputs = fixture(args.fixtures, args.case)
    record, images = qualify(args, inputs)
    grants = [grant for grant in json.loads(args.grants.read_bytes()) if grant["pd"] == args.pd]
    require(len(grants) == 1 and grants[0]["ordinal"] == args.pd, "one RMS native owner grant required")
    args.out.mkdir()
    os.environ.update(K2RT_V04_ENABLE_SDNN="0", K2RT_V04_MIXED_ENGINES="0", K2RT_V04_RESIDENT_IMAGES="1")
    native = Native(args.native, replay=True, sdnn=False)
    samples, ratios = [], {"AB": [], "BA": []}
    try:
        native.open(grants)
        whole, chains = prepare(native, args.pd, inputs, images, negative)
        for pair in range(args.warm_pairs + 1):
            order = "B" if negative else args.first if pair < 2 or pair % 2 else args.first[::-1]
            elapsed = {}
            for arm in order:
                is_baseline = arm == "A"
                names = ("norm", "codes", "metadata") if is_baseline else ("stats", "codes", "metadata")
                destinations = (whole[2], *whole[4:6]) if is_baseline else (whole[3], *whole[6:8])
                for view in destinations:
                    poison_body(native, view)
                before = native.report()
                start = perf_counter_ns()
                native.execute(chains[arm])
                stop = perf_counter_ns()
                after = native.report()
                counts = counter_delta(before, after)
                require(counts["launch_attempts"] == counts["launches"] == 2 and counts["waits"] == 1
                        and all(counts[key] == 0 for key in ("h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes",
                                                             "code_d2h_bytes", "allocations", "releases", "bindings"))
                        and not any(after[key] for key in BUSY), "RMS resident interval physical counters")
                hashes = {}
                for key, view in zip(names, destinations, strict=True):
                    result = read_guarded(native, view)
                    path = args.out / f"pair-{pair:03}-{arm}-{key}.bin"
                    path.write_bytes(result)
                    hashes[key] = digest(result)
                    wanted = record["stats_sha256"] if key == "stats" else record["baseline" if is_baseline else "candidate"][key]
                    require(hashes[key] == wanted, f"RMS arm {arm} differs from independent {key} reference")
                elapsed[arm] = stop - start
                samples.append(dict(pair=pair, arm=arm, order=order, start_ns=start, elapsed_ns=stop - start,
                                    sha256=hashes, counters=counts))
            if pair:
                ratios[order].append(elapsed["A"] / elapsed["B"])
        for view, payload in zip(whole[:2], inputs, strict=True):
            require(read_guarded(native, view) == payload, "RMS input and gamma changed")
    finally:
        if native.session:
            require(native.close() == 0 and not native.session, "RMS owner not retired")
    report = dict(event="hpc_rms_pass", schema=1, run_id=args.out.name, case=args.case, pd=args.pd, geometry=(1, WIDTH),
                  mode=MODE, physical_launches=2 * len(samples), sentinel_before_every_trial=True, guards=True,
                  reference=record["metrics"], matching_codes=record["matching_codes"], image_sha256={
                      name: digest(image) for name, image in images.items()}, proof_sha256=args.proof_sha256,
                  input_sha256=record["inputs"], provider_sha256=args.native_sha256, samples=samples,
                  warm_ratios_by_order=ratios, median_paired_ratio_by_order={o: median(p) for o, p in ratios.items() if p})
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}))


def main():
    parser = ArgumentParser(description=__doc__)
    for option in ("native", "grants", "build", "proof", "fixtures", "rms-baseline", "pack-baseline", "out"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--native-sha256", required=True)
    parser.add_argument("--proof-sha256", required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), required=True)
    parser.add_argument("--case", choices=CASES, required=True)
    parser.add_argument("--warm-pairs", type=int, default=0)
    parser.add_argument("--first", choices=("AB", "BA"), default="AB")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
