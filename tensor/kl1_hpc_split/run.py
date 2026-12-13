# SPDX-License-Identifier: Apache-2.0
"""Run a linked-proof-qualified paged13 versus split-KV pair on one owner."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, View, Wait, check_launch, overlaps
from runtime.native import Native, counter_delta
from tensor.kl1_paged13.contract import IMAGE_SHA256, fingerprint

from .contract import CASES, compare_full, fixture, inspect_scratch, scratch_span, splits_for
from .proof import source_digest


GUARD = bytes((i * 53 + 7) & 255 for i in range(256))
BUSY = ("pending_mask", "ambiguous_mask", "failed")
MODE = "resident graph first host submission through one terminal wait, no payload transfer or validation"


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def checked(path, expected):
    data = path.read_bytes()
    require(digest(data) == expected, f"digest mismatch for {path.name}")
    return data


def kernel(operation, symbol, formats, layouts, spans, scalars):
    return Kernel(Signature(operation, formats, layouts), symbol, (BUFFER,) * len(spans) + (U32,) * scalars,
                  4, 16, frozenset({"kl1.cl4.core16"}), lambda _: spans)


def admit(args, case, inputs, reference):
    proof_bytes = checked(args.proof, args.proof_sha256)
    proof = json.loads(proof_bytes)
    require(proof.get("schema") == 1 and proof.get("source_sha256") == source_digest()
            and proof.get("baseline_image_sha256") == IMAGE_SHA256
            and proof.get("rejected") == {"split": 33, "merge": 15}, "split-KV proof identity")
    records = [record for record in proof["cases"] if record["case"] == args.case and record["shift"] == args.shift
               and tuple(record["scalars"]) == case.shape.scalars]
    require(len(records) == 1, "case and split count were not qualified by linked replay")
    record = records[0]
    require(tuple(record["input_sha256"]) == fingerprint(inputs) and record["reference_sha256"] == digest(reference),
            "case bytes differ from linked proof")
    baseline = checked(args.baseline, IMAGE_SHA256)
    split = checked(args.build / "a" / "split.bin", proof["images"]["split"]["bin"])
    merge = checked(args.build / "a" / "merge.bin", proof["images"]["merge"]["bin"])
    checked(args.native, args.native_sha256)
    return record, dict(zip(("baseline", "split", "merge"), (baseline, split, merge), strict=True))


def setup(native, pd, case, inputs, shift, images):
    shape = case.shape
    partial = scratch_span(shape, shift)
    body_spans = (*shape.spans[:-1], shape.spans[-1], partial, shape.spans[-1])
    outputs = tuple(b"\xA5" * size for size in (body_spans[4], body_spans[5], body_spans[6]))
    whole = tuple(View(pd, slot, 0, span + 2 * len(GUARD)) for slot, span in enumerate(body_spans))
    views = tuple(View(view.owner, view.allocation, len(GUARD), span)
                  for view, span in zip(whole, body_spans, strict=True))
    require(not any(overlaps(left, right) for i, left in enumerate(views) for right in views[i + 1:]),
            "split-KV views overlap")
    for view, body in zip(whole, (*inputs, *outputs), strict=True):
        native.allocate(view.owner, view.allocation, view.size)
        native.upload(view, GUARD + body + GUARD)
    # Q, K, V, metadata inputs are physically identical in both arms.
    q, k, v, meta, base_y, scratch, split_y = views
    source_format = ("f32", "f32", "f32", "u32")
    source_layout = ("query-head32", "key-page16", "value-page16", "prefix-page-table")
    base_kernel = kernel("paged13", "k2rt_paged13", (*source_format, "f32"), (*source_layout, "query-head32"),
                         shape.spans, len(shape.scalars))
    split_kernel = kernel("hpc_split", "k2rt_hpc_split", (*source_format, "u32"), (*source_layout, "split-state"),
                          (*shape.spans[:-1], partial), len(shape.scalars) + 1)
    merge_kernel = kernel("hpc_merge", "k2rt_hpc_merge", ("u32", "f32"), ("split-state", "query-head32"),
                          (partial, shape.spans[-1]), 3)
    base = Launch(pd, base_kernel, (q, k, v, meta, base_y, *shape.scalars))
    split = Launch(pd, split_kernel, (q, k, v, meta, scratch, *shape.scalars, shift))
    merge = Launch(pd, merge_kernel, (scratch, split_y, shape.queries, shape.heads, shift))
    for key, launch in zip(("baseline", "split", "merge"), (base, split, merge), strict=True):
        check_launch(launch, launch.kernel, native.extents)
        raw = images[key]
        native.bind(pd, launch.kernel, {"sha256": digest(raw), "pc": 0}, raw, engine="cl")
    commands = {"A": (base, Wait(pd)), "B": (split, merge, Wait(pd))}
    for chain in commands.values():
        native.prevalidate(chain)
    return whole, commands


def read_guarded(native, view):
    raw = native.download(view)
    require(raw[:len(GUARD)] == raw[-len(GUARD):] == GUARD, f"guard changed at allocation {view.allocation}")
    return raw[len(GUARD):-len(GUARD)]


def poison_body(native, view):
    span = view.size - 2 * len(GUARD)
    body = View(view.owner, view.allocation, len(GUARD), span)
    native.upload(body, b"\xA5" * span)


def run(args):
    require(args.warm_pairs == 0 or args.warm_pairs >= 4, "performance requires at least four warm pairs")
    case, inputs, reference = fixture(args.case, network=args.network, image=args.image, block=args.block)
    record, images = admit(args, case, inputs, reference)
    grants = [grant for grant in json.loads(args.grants.read_bytes()) if grant["pd"] == args.pd]
    require(len(grants) == 1 and grants[0]["ordinal"] == args.pd, "one isolated native owner grant required")
    args.out.mkdir()
    (args.out / "reference.f32").write_bytes(reference)
    os.environ.update(K2RT_V04_ENABLE_SDNN="0", K2RT_V04_MIXED_ENGINES="0", K2RT_V04_RESIDENT_IMAGES="1")
    native = Native(args.native, replay=True, sdnn=False)
    samples = []
    first = args.first
    try:
        native.open(grants)
        whole, commands = setup(native, args.pd, case, inputs, args.shift, images)
        state_counts = None
        for pair in range(args.warm_pairs + 1):
            order = first if pair < 2 or pair % 2 else first[::-1]
            for arm in order:
                destination = whole[4 if arm == "A" else 6]
                poison_body(native, destination)
                if arm == "B":
                    poison_body(native, whole[5])
                before = native.report()
                start = perf_counter_ns()
                native.execute(commands[arm])
                stop = perf_counter_ns()
                after = native.report()
                delta = counter_delta(before, after)
                launches = 1 if arm == "A" else 2
                expected = dict(launches=launches, launch_attempts=launches, waits=1)
                require(all(delta[key] == value for key, value in expected.items())
                        and all(delta[key] == 0 for key in ("h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes",
                                                            "code_d2h_bytes", "allocations", "releases", "bindings"))
                        and not any(after[key] for key in BUSY), "device graph counters or pending owner state")
                actual = read_guarded(native, destination)
                name = f"pair-{pair:03}-{arm}.f32"
                (args.out / name).write_bytes(actual)
                if arm == "B":
                    require(digest(actual) == record["output_sha256"], "candidate output differs from linked replay")
                    if pair == 0:
                        scratch = read_guarded(native, whole[5])
                        (args.out / "scratch.bin").write_bytes(scratch)
                        require(digest(scratch) == record["scratch_sha256"], "scratch differs from linked replay")
                        state_counts = inspect_scratch(case, args.shift, inputs, scratch)
                samples.append({"pair": pair, "order": order, "arm": arm, "file": name, "start_ns": start,
                                "elapsed_ns": stop - start, "counters": delta, "sha256": digest(actual),
                                "metrics": compare_full(case, reference, actual)})
        for view, expected_input in zip(whole[:4], inputs, strict=True):
            require(read_guarded(native, view) == expected_input, "read-only Q, K, V, or metadata changed")
        read_guarded(native, whole[5])
    finally:
        if native.session:
            require(native.close() == 0 and not native.session, "split-KV native owner retained")

    paired = {"AB": [], "BA": []}
    for offset in range(2, len(samples), 2):
        a, b = samples[offset:offset + 2]
        if a["arm"] != "A":
            a, b = b, a
        paired[a["order"]].append(a["elapsed_ns"] / b["elapsed_ns"])
    report = {
        "event": "hpc_split_pass", "schema": 2, "run_id": args.out.name,
        "case": args.case, "pd": args.pd, "shape": case.shape.scalars,
        "visible": case.lengths, "splits": splits_for(args.shift), "scratch_bytes": scratch_span(case.shape, args.shift),
        "mode": MODE, "provider_sha256": args.native_sha256, "proof_sha256": args.proof_sha256,
        "input_sha256": fingerprint(inputs), "reference_sha256": digest(reference), "guards": True,
        "image_sha256": {name: digest(raw) for name, raw in images.items()}, "state_counts": state_counts,
        "physical_launches": 3 * (args.warm_pairs + 1), "sentinel_before_every_trial": True, "samples": samples,
        "warm_ratios_by_order": paired,
        "median_paired_ratio_by_order": {key: median(values) for key, values in paired.items() if values},
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}))


def main():
    cli = ArgumentParser(description=__doc__)
    for option in ("native", "grants", "build", "proof", "baseline", "out"):
        cli.add_argument("--" + option, type=Path, required=True)
    cli.add_argument("--native-sha256", required=True)
    cli.add_argument("--proof-sha256", required=True)
    cli.add_argument("--pd", type=int, choices=(0, 1), required=True)
    cli.add_argument("--case", choices=CASES, required=True)
    cli.add_argument("--shift", type=int, choices=range(5), required=True)
    cli.add_argument("--warm-pairs", type=int, default=0)
    cli.add_argument("--first", choices=("AB", "BA"), default="AB")
    cli.add_argument("--network", type=Path)
    cli.add_argument("--image", type=int, default=0)
    cli.add_argument("--block", type=int, default=0)
    run(cli.parse_args())


if __name__ == "__main__":
    main()
