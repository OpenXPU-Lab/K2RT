# SPDX-License-Identifier: Apache-2.0
"""Check one guarded, paired KL1 paged attention workload on an isolated PD."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, View, Wait, check_launch
from runtime.native import Native, counter_delta
from tensor.kl1_paged13.contract import IMAGE_SHA256, Shape, compare, fingerprint, make_fixture
from .fixtures import LAYOUTS, MODE, TIMED_COUNTS, WORKLOADS, make_reference, schedule


GUARD = bytes((i * 53 + 7) & 255 for i in range(256))
BUSY = ("pending_mask", "ambiguous_mask", "failed")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run(args):
    require(sha256(args.native.read_bytes()).hexdigest() == args.native_sha256, "paged provider identity")
    raw = args.image.read_bytes()
    require(sha256(raw).hexdigest() == IMAGE_SHA256, "paged linked image identity")
    grants = [grant for grant in json.loads(args.grants.read_bytes()) if grant["pd"] == args.pd]
    require(len(grants) == 1 and grants[0]["ordinal"] == args.pd, "paged isolated owner")
    plan = json.loads(args.plan.read_bytes())
    case = WORKLOADS[plan["workload"]]
    fields, lengths = case.geometry, case.visible
    layouts = tuple(plan["layouts"])
    pairs, variant, noop = case.pairs, case.variant, case.noop
    require(plan["image_sha256"] == IMAGE_SHA256 and tuple(plan["geometry"]) == fields
            and tuple(plan["visible"]) == lengths and plan["warm_pairs"] == pairs
            and plan["variant"] == variant and plan["noop"] is noop and layouts in (case.layouts, case.layouts[::-1]),
            "paged qualified plan identity")

    inputs, initials, guarded, commands, shapes = {}, {}, {}, {}, {}
    outputs, metrics, samples, references = {}, {}, [], {}
    signature = Signature("paged13", ("f32", "f32", "f32", "u32", "f32"),
                          ("query-head32", "key-page16", "value-page16", "prefix-page-table", "query-head32"))
    for layout in layouts:
        name = LAYOUTS[layout]
        shape = shapes[name] = Shape(*fields, layout)
        inputs[name] = make_fixture(shape, lengths, variant)
        require(fingerprint(inputs[name]) == tuple(plan["input_sha256"][name]), f"paged {name} fixture identity")
        initials[name] = b"\xa5" * shape.spans[-1]
        reference = args.plan.with_name(name + "-ref.bin").read_bytes()
        require(sha256(reference).hexdigest() == plan["reference_sha256"][name], "paged oracle identity")
        require(reference == make_reference(case, shape, inputs[name]), "paged reference differs from the regenerated CPU oracle")
        references[name] = reference

    args.out.mkdir()
    os.environ["K2RT_V04_ENABLE_SDNN"] = "0"
    os.environ["K2RT_V04_MIXED_ENGINES"] = "0"
    os.environ["K2RT_V04_RESIDENT_IMAGES"] = "1"
    native = Native(args.native, replay=True, sdnn=False)
    try:
        native.open(grants)
        for layout in layouts:
            name = LAYOUTS[layout]
            shape = shapes[name]
            spans = shape.spans
            first_slot = len(spans) * layout
            whole = guarded[name] = tuple(View(args.pd, first_slot + i, 0, span + 2 * len(GUARD))
                                           for i, span in enumerate(spans))
            slices = tuple(View(view.owner, view.allocation, len(GUARD), span)
                           for view, span in zip(whole, spans, strict=True))
            for view, body in zip(whole, (*inputs[name], initials[name]), strict=True):
                native.allocate(view.owner, view.allocation, view.size)
                native.upload(view, GUARD + body + GUARD)
            kernel = Kernel(signature, "k2rt_paged13", (BUFFER,) * len(spans) + (U32,) * len(shape.scalars),
                            4, 16, frozenset({"kl1.cl4.core16"}), lambda _, required=spans: required)
            scalars = (*shape.scalars[:-1], 2) if noop else shape.scalars
            launch = Launch(args.pd, kernel, (*slices, *scalars))
            check_launch(launch, kernel, native.extents)
            commands[name] = (launch, Wait(args.pd))
            native.bind(args.pd, kernel, {"sha256": IMAGE_SHA256, "pc": 0}, raw, engine="cl")
            native.prevalidate(commands[name])

        for name, phase, pair in schedule(layouts, pairs):
            before = native.report()
            start = perf_counter_ns()
            native.execute(commands[name])
            elapsed = perf_counter_ns() - start
            after = native.report()
            counts = counter_delta(before, after)
            require(all(counts[key] == expected for key, expected in TIMED_COUNTS.items())
                    and not any(after[key] for key in BUSY), "paged execution counters or retirement")
            samples.append(dict(layout=name, phase=phase, pair=pair, elapsed_ns=elapsed, counters=counts))

        for layout in layouts:
            name = LAYOUTS[layout]
            bodies = []
            for view in guarded[name]:
                result = native.download(view)
                require(result[:len(GUARD)] == result[-len(GUARD):] == GUARD, "paged allocation guard changed")
                bodies.append(result[len(GUARD):-len(GUARD)])
            require(tuple(bodies[:-1]) == inputs[name], "paged query, KV cache or metadata changed")
            output = outputs[name] = bodies[-1]
            folder = args.out / name
            folder.mkdir()
            (folder / "y.bin").write_bytes(output)
            golden = references[name]
            if noop:
                require(output == initials[name] == golden, "invalid paged launch changed output")
                metrics[name] = {"noop": True}
            else:
                metrics[name] = compare(shapes[name], lengths, golden, output)
            linked_hash = plan["linked_output_sha256"].get(name)
            if linked_hash is not None:
                require(sha256(output).hexdigest() == linked_hash, "paged linked replay output mismatch")
        if len(layouts) == 2:
            require(outputs["contiguous"] == outputs["paged"], "paged and contiguous output differ byte for byte")
    finally:
        if native.session:
            require(native.close() == 0 and not native.session, "paged owner retained")

    summary = {}
    for layout in layouts:
        name = LAYOUTS[layout]
        warm = [sample["elapsed_ns"] for sample in samples if sample["phase"] == "warm" and sample["layout"] == name]
        summary[name] = {
            "first_ns": next(sample["elapsed_ns"] for sample in samples if sample["phase"] == "first" and sample["layout"] == name),
            "warm_median_ns": median(warm) if warm else None,
            "output_sha256": sha256(outputs[name]).hexdigest(),
            **metrics[name],
        }
    report = dict(event="paged13_pass", workload=case.name, pd=args.pd, geometry=fields, visible=lengths, variant=variant,
                  image_sha256=IMAGE_SHA256, native_sha256=args.native_sha256, guards=True, paired_bitwise=len(layouts) == 2,
                  mode=MODE, timing=samples, layouts=summary)
    (args.out / "paged13.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for option in ("native", "grants", "image", "plan", "out"):
        cli.add_argument("--" + option, type=Path, required=True)
    cli.add_argument("--native-sha256", required=True)
    cli.add_argument("--pd", type=int, choices=(0, 1), required=True)
    run(cli.parse_args())
