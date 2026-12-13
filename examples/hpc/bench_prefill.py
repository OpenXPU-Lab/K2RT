# SPDX-License-Identifier: Apache-2.0
"""Paired M28 projections from FP32, sharing the same contiguous W8 planes."""

from argparse import ArgumentParser
import json
from pathlib import Path
from zipfile import ZipFile

from compiler.v04.commands import View, Wait
from compiler.v04.packed_graph import GUARD
from examples.kl1_v04.harness import parse_grants
from runtime.native import Native
from tensor.kl1_hpc_dense import bench_packed, plan
from tensor.kl1_hpc_dense.bench import schedule
from tensor.kl1_hpc_dense.run import KEYS, check, digest
from tensor.kl1_hpc_exact import quad
from tensor.kl1_hpc_simd import lowering, contract as split
from .bench_exact import timed


SHAPES = frozenset((28, n, g, n) for n, g in ((512, 64), (2048, 64), (6144, 64), (2048, 192)))


def control(shape):
    check(all(type(x) is int for x in shape) and tuple(shape) in SHAPES, "unverified prefill geometry")
    return "simd" if shape[2] == 64 else "exact"


def layout(pd, shape, values):
    encoder = control(shape)
    check(type(pd) is int and pd in (0, 1), "prefill domain")
    check(len(values["x"]) == 28 * shape[2] * 128, "prefill activation extent")
    arenas, guards, views, targets, graphs = bench_packed.layout(pd, shape, values)
    targets["dense"].append((views["partial"], values["partial"]))
    if encoder == "exact":
        return arenas, guards, views, targets, graphs
    params = lowering.shape_params((4, shape[2]))
    stride = lowering.scratch_bytes(params[:2])
    scratch = bytearray()
    parts = []
    for block in range(7):
        guards.append(View(pd, 2, len(scratch), len(GUARD)))
        scratch.extend(GUARD)
        peak = View(pd, 2, len(scratch), stride)
        scratch.extend(b"\xa5" * stride)
        parts.append(peak)
    guards.append(View(pd, 2, len(scratch), len(GUARD)))
    scratch.extend(GUARD)
    arenas = (*arenas, (View(pd, 2, 0, len(scratch)), bytes(scratch)))
    capacities = {(pd, view.allocation): view.size for view, _ in arenas}
    check(sum(capacities.values()) < 128 << 20, "prefill buffer budget")
    chain = []
    for block, peak in enumerate(parts):
        pack, product = graphs["four"][2 * block:2 * block + 2]
        x, codes, meta = pack.arguments[:3]
        offset = x.offset - views["x"].offset
        check(offset == block * x.size, "prefill source subview")
        targets["four"].append((peak, split.peaks(values["x"][offset:offset+x.size], params)))
        chain.extend(lowering.lower_pack(pd, x, peak, codes, meta, params[:2], capacities, variant=encoder))
        chain.append(product)
    graphs["four"] = (*chain, Wait(pd))
    return arenas, guards, views, targets, graphs


def binaries(directory, shape):
    images = plan.catalog(directory / "dense")
    four = quad.catalog(directory / "t4")
    if control(shape) == "simd":
        del four[quad.PACK.symbol]
        four.update(lowering.catalog(directory / "split", "simd"))
    return {**images, **four}


def alternative(pd, shape, arenas, views, targets, graphs, against):
    from tensor.kl1_hpc_dense import scaleadd
    check(against in ("four", "dense"), "unknown comparison")
    capacity = {(pd, view.allocation): view.size for view, _ in arenas}
    args = [views[k] for k in ("x", "a", "meta", "w", "s", "partial", "expected")]
    commands = scaleadd.lower(pd, *args, shape, capacity)
    return ({against: targets[against], "scaleadd": targets["dense"]},
            {against: graphs[against], "scaleadd": (*commands, Wait(pd))})


def run(args):
    check(digest(args.native.read_bytes()) == args.native_sha256, "prefill native identity")
    grants, grant_sha = parse_grants(args.grants, {args.pd})
    raw = (args.data / "case.json").read_bytes()
    check(digest(raw) == args.case_sha256, "prefill data identity")
    spec = json.loads(raw)
    shape = tuple(spec["shape"])
    values = {name: (args.data / (name + ".bin")).read_bytes() for name in (*KEYS, "x")}
    check({name: digest(buf) for name, buf in values.items()} == spec["sha256"], "prefill operands")
    check(len(spec["relative_l2"]) == 28 and all(0 <= v <= 0.001 for v in spec["relative_l2"]),
          "prefill calibration")
    arenas, guards, views, targets, graphs = layout(args.pd, shape, values)
    images = binaries(args.images, shape)
    sequence = tuple(schedule(args.pairs, args.reverse))
    if args.scaleadd_vs:
        from tensor.kl1_hpc_dense import scaleadd
        targets, graphs = alternative(args.pd, shape, arenas, views, targets, graphs, args.scaleadd_vs)
        images.update(scaleadd.catalog(args.images / "scaleadd"))
        used = {op.kernel.symbol for graph in graphs.values() for op in graph[:-1]}
        images = {name: value for name, value in images.items() if name in used}
        sequence = tuple((phase, pair, args.scaleadd_vs if arm == "four" else "scaleadd")
                         for phase, pair, arm in sequence)
    kernels = {op.kernel.symbol: op.kernel for graph in graphs.values() for op in graph[:-1]}
    check(kernels.keys() == images.keys(), "prefill image coverage")
    output = views["expected"]
    poison = values["expected"].translate(bytes(reversed(range(256))))
    args.out.mkdir(parents=True)
    native = Native(args.native, replay=True, mixed=True, sdnn=True)
    runs = []
    try:
        native.open(grants)
        for view, blob in arenas:
            native.allocate(args.pd, view.allocation, view.size)
            native.upload(view, blob)
        for symbol, kernel in kernels.items():
            descriptor, payload = images[symbol]
            engine = "cl" if "kl1.cl4.core16" in kernel.capabilities else "sdnn"
            native.bind(args.pd, kernel, descriptor, payload, engine=engine)
        for graph in graphs.values():
            native.prevalidate(graph)
        for index, (phase, pair, arm) in enumerate(sequence):
            native.upload(output, poison)
            if phase == "verify":
                for view, expected in targets[arm]:
                    native.upload(view, expected.translate(bytes(reversed(range(256)))))
            trial = dict(phase=phase, pair=pair, arm=arm, **timed(native, graphs[arm]))
            observed = native.download(output)
            (args.out / f"run-{index:03}.f32").write_bytes(observed)
            trial.update(output_sha256=digest(observed), bitwise=observed == values["expected"])
            if phase == "verify":
                trial["readbacks"] = []
                with ZipFile(args.out / f"run-{index:03}-aux.npz", "w") as archive:
                    for part, (view, wanted) in enumerate(targets[arm]):
                        data = native.download(view)
                        member = f"buffer_{part:02}"
                        bench_packed.record_array(archive, member, data, "|u1")
                        trial["readbacks"].append(dict(member=member, size=view.size, sha256=digest(data),
                                                       expected=digest(wanted), exact=data == wanted))
            (args.out / f"run-{index:03}.json").write_text(json.dumps(trial), encoding="ascii")
            runs.append(trial)
            check(trial["bitwise"] and all(r["exact"] for r in trial.get("readbacks", ())), "prefill differences")
            check(all(native.download(g) == GUARD for g in guards), "prefill guard")
        check(all(native.download(views[k]) == values[k] for k in ("x", "w", "s")), "prefill input changed")
    finally:
        if native.session:
            check(native.close() == 0 and not native.session, "live prefill owner after close")
    report = dict(schema="k2rt.hpc.prefill.v1", shape=shape, fixture=spec, pd=args.pd, pairs=args.pairs,
                  reverse=args.reverse, encoder=control(shape), runs=runs, grant_sha256=grant_sha,
                  images={k: v[0]["sha256"] for k, v in images.items()}, native=args.native_sha256,
                  timing="resident FP32 X to FP32 Y including all launches and one final wait")
    if args.scaleadd_vs:
        report.update(schema="k2rt.hpc.prefill.scaleadd.v1", against=args.scaleadd_vs)
    (args.out / "report.json").write_text(json.dumps(report, allow_nan=False), encoding="ascii")
    print(json.dumps(dict(event="hpc_prefill_pass", pd=args.pd, shape=shape, runs=len(runs))), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("native", "grants", "images", "data", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--native-sha256", required=True)
    parser.add_argument("--case-sha256", required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), required=True)
    parser.add_argument("--pairs", type=int, default=0)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--scaleadd-vs", choices=("four", "dense"))
    run(parser.parse_args())
