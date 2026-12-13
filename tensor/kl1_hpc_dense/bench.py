# SPDX-License-Identifier: Apache-2.0
"""Pair resident T4 products against dense partials plus their CL finish."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter_ns

from compiler.v04.commands import Launch, View, Wait, check_launch
from compiler.v04.packed_graph import GUARD
from examples.kl1_v04.harness import parse_grants
from runtime.native import Native, counter_delta
from tensor.kl1_hpc_four import contract as four

from .contract import FINISH, PRODUCT, geometry
from .run import KEYS, check, digest, setup


def schedule(pairs, reverse):
    if type(pairs) is not int or not 0 <= pairs <= 100:
        raise ValueError("dense pair count")
    arms = ("dense", "four") if reverse else ("four", "dense")
    for arm in arms:
        yield "verify", 0, arm
    if pairs:
        for arm in reversed(arms):
            yield "warmup", 0, arm
        for index in range(pairs):
            for arm in (arms if index % 2 == 0 else reversed(arms)):
                yield "timed", index + 1, arm


def layout(pd, shape, values):
    m, n, groups, pitch = shape
    rows, slices, _ = geometry(m, groups)
    main, blob, guards, views, dense = setup(pd, shape, values, "full")
    packed = values["a"]
    t4_codes = four.pack_spans((4, groups))[1]
    scratch = bytearray()
    launches, control_guards, code_views = [], [], []
    for first in range(0, m, 4):
        control_guards.append(View(pd, 1, len(scratch), len(GUARD)))
        scratch.extend(GUARD)
        codes = View(pd, 1, len(scratch), t4_codes)
        for group in range(groups):
            start = (group * rows + first * 4) * 32
            scratch.extend(packed[start:start+512])
        scratch.extend(bytes(512))
        code_views.append(codes)
        control_guards.append(View(pd, 1, len(scratch), len(GUARD)))
        scratch.extend(GUARD)
        meta = View(pd, 0, views["meta"].offset + first * slices * 64, 4 * slices * 64)
        output = View(pd, 0, views["expected"].offset + first * pitch * 4, (3 * pitch + n) * 4)
        launches.append(Launch(pd, four.PRODUCT, (codes, views["w"], views["s"], meta, output, 4, n, groups, pitch)))
    alternate = View(pd, 1, 0, len(scratch))
    check(main.size + alternate.size < 128 << 20, "dense comparison allocation budget")
    for command in launches:
        check_launch(command, command.kernel, {(pd, 0): main.size, (pd, 1): alternate.size})
    graphs = dict(four=(*launches, Wait(pd)), dense=dense)
    return ((main, blob), (alternate, bytes(scratch))), (*guards, *control_guards), views, tuple(code_views), graphs


def read_files(args, shape):
    admission = json.loads(args.proof.read_bytes())
    check(list(shape) in [case["shape"] for case in admission["cases"]], "dense comparison shape proof")
    baseline = four.catalog(args.four_images)
    bound = {four.PRODUCT.symbol: baseline[four.PRODUCT.symbol]}
    for name, kernel in (("product", PRODUCT), ("finish", FINISH)):
        image = (args.images / f"{name}.bin").read_bytes()
        identity = admission["images"][name]["bin"]
        check(digest(image) == identity, "dense comparison image identity")
        bound[kernel.symbol] = dict(pc=0, sha256=identity), image
    return bound


def run(args):
    check(digest(args.native.read_bytes()) == args.native_sha256, "dense comparison native identity")
    grants, grant_sha = parse_grants(args.grants, {args.pd})
    spec = json.loads((args.data / "case.json").read_bytes())
    shape = tuple(spec["shape"])
    values = {key: (args.data / f"{key}.bin").read_bytes() for key in KEYS}
    check(all(digest(raw) == spec["sha256"][key] for key, raw in values.items()), "dense comparison fixture identity")
    images = read_files(args, shape)
    arenas, guards, views, control_codes, graphs = layout(args.pd, shape, values)
    alternate = arenas[1][1]
    args.out.mkdir(parents=True)
    native = Native(args.native, replay=True, mixed=True, sdnn=True)
    runs = []
    try:
        native.open(grants)
        for view, raw in arenas:
            native.allocate(args.pd, view.allocation, view.size)
            native.upload(view, raw)
        for kernel, engine in ((four.PRODUCT, "sdnn"), (PRODUCT, "sdnn"), (FINISH, "cl")):
            descriptor, image = images[kernel.symbol]
            native.bind(args.pd, kernel, descriptor, image, engine=engine)
        for graph in graphs.values():
            native.prevalidate(graph)
        for index, (phase, pair, arm) in enumerate(schedule(args.pairs, args.reverse)):
            graph = graphs[arm]
            native.upload(views["expected"], b"\xa5" * views["expected"].size)
            if arm == "dense" and phase == "verify":
                native.upload(views["partial"], b"\xa5" * views["partial"].size)
            before = native.report()
            start = perf_counter_ns()
            native.execute(graph)
            stop = perf_counter_ns()
            after = native.report()
            counts = counter_delta(before, after)
            check(stop > start and counts["launch_attempts"] == counts["launches"] == len(graph) - 1
                  and counts["waits"] == 1 and not any(counts[key] for key in (
                      "h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes", "code_d2h_bytes",
                      "allocations", "releases", "bindings"))
                  and not any(after[key] for key in ("failed", "pending_mask", "ambiguous_mask")),
                  "dense comparison graph retirement")
            output = native.download(views["expected"])
            (args.out / f"run-{index:03}.f32").write_bytes(output)
            record = dict(phase=phase, pair=pair, arm=arm, start_ns=start, stop_ns=stop, elapsed_ns=stop-start,
                          counters=counts, output_sha256=digest(output), bitwise=output == values["expected"])
            (args.out / f"run-{index:03}.json").write_text(json.dumps(record), encoding="ascii")
            runs.append(record)
            check(record["bitwise"], "dense comparison complete output")
            if arm == "dense" and phase == "verify":
                partial = native.download(views["partial"])
                (args.out / f"partial-{index:03}.f32").write_bytes(partial)
                check(partial == values["partial"], "dense comparison K1024 partials")
            check(all(native.download(guard) == GUARD for guard in guards), "dense comparison canary changed")
        check(all(native.download(views[name]) == values[name] for name in ("a", "w", "s", "meta")),
              "dense comparison immutable input changed")
        for view in control_codes:
            check(native.download(view) == alternate[view.offset:view.offset+view.size], "T4 control activation input changed")
    finally:
        if native.session:
            check(native.close() == 0 and not native.session, "live dense comparison owner after close")
    report = dict(schema="k2rt.hpc.dense.bench.v1", shape=shape, fixture=spec, pd=args.pd,
                  images={name: value[0]["sha256"] for name, value in images.items()}, native=args.native_sha256,
                  grant_sha256=grant_sha, proof_sha256=digest(args.proof.read_bytes()), pairs=args.pairs,
                  reverse=args.reverse, runs=runs, shared_weight_bytes=views["w"].size + views["s"].size,
                  timing="resident packed A and W through products and one trailing wait; dense includes CL finish")
    (args.out / "report.json").write_text(json.dumps(report, allow_nan=False), encoding="ascii")
    print(json.dumps(dict(event="hpc_dense_bench_pass", pd=args.pd, shape=shape, runs=len(runs))), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("native", "grants", "images", "four-images", "data", "proof", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--native-sha256", required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), required=True)
    parser.add_argument("--pairs", type=int, default=0)
    parser.add_argument("--reverse", action="store_true")
    run(parser.parse_args())
