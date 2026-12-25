# SPDX-License-Identifier: Apache-2.0
"""Compare two dense SDNN products on the same resident operand views."""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter_ns

from compiler.v04.commands import Launch, check_launch
from compiler.v04.packed_graph import GUARD
from examples.kl1_v04.harness import parse_grants
from runtime.native import Native, counter_delta

from .bench import schedule as pair_schedule
from .contract import FINISH, PRODUCT
from .run import KEYS, check, digest, setup


SCALEADD = replace(PRODUCT, symbol="k2rt_hpc_dense_scaleadd_product",
                   signature=replace(PRODUCT.signature, operation="hpc_dense_scaleadd_product"))


def schedule(pairs, reverse):
    for phase, pair, arm in pair_schedule(pairs, reverse):
        yield phase, pair, "current" if arm == "four" else "scaleadd"


def layout(pd, shape, values, product_only):
    arena, blob, guards, views, current = setup(pd, shape, values, "product" if product_only else "full")
    scaleadd = Launch(pd, SCALEADD, current[0].arguments)
    check_launch(scaleadd, SCALEADD, {(pd, 0): arena.size})
    return arena, blob, guards, views, dict(current=current, scaleadd=(scaleadd, *current[1:]))


def run(args):
    check(digest(args.native.read_bytes()) == args.native_sha256, "dense scale-add provider identity")
    grants, grant_sha = parse_grants(args.grants, {args.pd})
    spec = json.loads((args.data / "case.json").read_bytes())
    shape = tuple(spec["shape"])
    cert_raw = args.proof.read_bytes()
    certificate = json.loads(cert_raw)
    check(any(c["shape"] == list(shape) for c in certificate["cases"]), "dense scale-add proof shape")
    data = {key: (args.data / f"{key}.bin").read_bytes() for key in KEYS}
    check(all(digest(value) == spec["sha256"][key] for key, value in data.items()), "dense scale-add fixture bytes")
    arena, blob, guards, views, graphs = layout(args.pd, shape, data, args.product_only)
    args.out.mkdir(parents=True)
    native = Native(args.native, replay=True, mixed=not args.product_only, sdnn=True)
    output, scratch = views["expected"], views["partial"]
    runs, images = [], {}
    try:
        native.open(grants)
        native.allocate(args.pd, arena.allocation, arena.size)
        native.upload(arena, blob)
        items = [("current", PRODUCT, "sdnn"), ("product", SCALEADD, "sdnn")]
        if not args.product_only:
            items.append(("finish", FINISH, "cl"))
        for stem, kernel, engine in items:
            image = (args.images / f"{stem}.bin").read_bytes()
            identity = certificate["images"][stem]["bin"]
            check(digest(image) == identity, "dense scale-add executable identity")
            native.bind(args.pd, kernel, dict(pc=0, sha256=identity), image, engine=engine)
            images[kernel.symbol] = identity
        for graph in graphs.values():
            native.prevalidate(graph)
        for index, (phase, pair, arm) in enumerate(schedule(args.pairs, args.reverse)):
            graph = graphs[arm]
            poison = b"\xa5" * output.size
            native.upload(output, poison)
            if phase == "verify":
                native.upload(scratch, b"\xa5" * scratch.size)
            before = native.report()
            start = perf_counter_ns()
            native.execute(graph)
            stop = perf_counter_ns()
            after = native.report()
            counters = counter_delta(before, after)
            y, partial = native.download(output), native.download(scratch)
            (args.out / f"run-{index:03}.f32").write_bytes(y)
            if phase == "verify":
                (args.out / f"scratch-{index:03}.f32").write_bytes(partial)
            row = dict(phase=phase, pair=pair, arm=arm, start_ns=start, stop_ns=stop, elapsed_ns=stop-start,
                       counters=counters, output_sha256=digest(y), partial_sha256=digest(partial),
                       exact=y == (poison if args.product_only else data["expected"]) and partial == data["partial"])
            (args.out / f"run-{index:03}.json").write_text(json.dumps(row), encoding="ascii")
            runs.append(row)
            check(row["exact"] and stop > start and counters["launch_attempts"] == counters["launches"] == len(graph)-1
                  and counters["waits"] == 1 and not any(counters[key] for key in (
                      "h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes", "code_d2h_bytes",
                      "allocations", "releases", "bindings"))
                  and not any(after[key] for key in ("failed", "pending_mask", "ambiguous_mask")), "dense scale-add output or counters")
            check(all(native.download(guard) == GUARD for guard in guards), "dense scale-add guard changed")
        check(all(native.download(views[key]) == data[key] for key in ("a", "w", "s", "meta")), "dense scale-add input changed")
    finally:
        if native.session:
            check(native.close() == 0 and not native.session, "live dense scale-add owner after close")
    report = dict(schema="k2rt.hpc.dense.scale-add.v1", fixture=spec, pd=args.pd, shape=shape, images=images,
                  proof_sha256=digest(cert_raw), native=args.native_sha256, grant_sha256=grant_sha, pairs=args.pairs,
                  reverse=args.reverse, product_only=args.product_only, runs=runs,
                  timing="two products share A8/W8/FP16 and partial views, optional identical CL finish, one wait")
    (args.out / "report.json").write_text(json.dumps(report, allow_nan=False), encoding="ascii")
    print(json.dumps(dict(event="hpc_dense_scaleadd_pass", pd=args.pd, shape=shape, runs=len(runs))), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("native", "grants", "images", "proof", "data", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--native-sha256", required=True)
    cli.add_argument("--pd", type=int, choices=(0, 1), required=True)
    cli.add_argument("--pairs", type=int, default=0)
    cli.add_argument("--reverse", action="store_true")
    cli.add_argument("--product-only", action="store_true")
    run(cli.parse_args())
