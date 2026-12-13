# SPDX-License-Identifier: Apache-2.0
"""Compare expanded and compact scale products on the same resident T4 buffers."""

from argparse import ArgumentParser
from dataclasses import replace
from importlib import import_module
import json
from pathlib import Path
from time import perf_counter_ns

from compiler.v04.commands import check_launch
from compiler.v04.packed_graph import GUARD
from examples.kl1_v04.harness import parse_grants
from runtime.native import Native, counter_delta
from tensor.kl1_hpc_four import contract, product_ew

from .bench_four import check, digest, prepare, schedule


def execute_graph(native, graph):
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
          and not any(after[key] for key in ("failed", "pending_mask", "ambiguous_mask")), "EW graph retirement")
    return dict(start_ns=start, stop_ns=stop, elapsed_ns=stop-start, counters=counts)


def layout(pd, spec, values, packer, product_only):
    dims = tuple(spec["shape"])
    check(dims in product_ew.PROVED_SHAPES, "EW product comparison requires a certified shape")
    slots, storage, guards, controls, buffers = prepare(pd, spec, values, {"four": (4, contract)})
    source, arena, _, _ = slots
    capacity = {(pd, source.allocation): source.size, (pd, arena.allocation): arena.size}
    control_pack, control_product, wait = controls["four"]
    candidate_product = replace(control_product, kernel=product_ew.PRODUCT)
    pack = replace(control_pack, kernel=packer.PACK)
    check((packer.PACK.cluster_count, packer.PACK.core_count, packer.PACK.kinds)
          == (contract.PACK.cluster_count, contract.PACK.core_count, contract.PACK.kinds)
          and packer.pack_spans((4, dims[2])) == contract.pack_spans((4, dims[2])), "shared PACK ABI")
    for launch in (pack, control_product, candidate_product):
        check_launch(launch, launch.kernel, capacity)
    pack_prefix = () if product_only else (pack,)
    graphs = {"four": (*pack_prefix, control_product, wait), "ew": (*pack_prefix, candidate_product, wait)}
    output, ((_, codes, metadata, _),) = buffers["four"]
    return slots, storage, guards, (output, codes, metadata), graphs, (pack, wait)


def run(args):
    check(digest(args.native.read_bytes()) == args.native_sha256, "EW comparison native identity")
    grants, grant_hash = parse_grants(args.grants, {args.pd})
    spec = json.loads((args.data / "case.json").read_bytes())
    values = {key: (args.data / f"{key}.bin").read_bytes() for key in ("x", "w", "s", "expected")}
    check(all(digest(blob) == spec["sha256"][key] for key, blob in values.items()), "EW fixture identity")
    packer = import_module(args.pack_module)
    slots, storage, guards, views, graphs, pack_graph = layout(args.pd, spec, values, packer, args.product_only)
    x, arena, w, s = slots
    output, codes, metadata = views
    groups = spec["shape"][2]
    expected_pack = contract.packed_reference(values["x"], 4, groups)
    check(packer.packed_reference(values["x"], 4, groups) == expected_pack, "pack module changes the activation contract")
    check(not any(expected_pack[1][start:start+4] != bytes(4) for start in range(4, metadata.size, 64)),
          "EW fixture has rejected activation slices")
    check(len(values["expected"]) == output.size, "EW pitched output extent")

    pin_sources = ((packer.PACK, packer.catalog(args.pack_images or args.four_images), "cl"),
                   (contract.PRODUCT, contract.catalog(args.four_images), "sdnn"),
                   (product_ew.PRODUCT, product_ew.catalog(args.four_images, args.ew_images), "sdnn"))
    order = tuple((phase, pair, "four" if old_arm == "two" else "ew")
                  for phase, pair, old_arm in schedule(args.pairs, args.reverse))
    args.out.mkdir(parents=True)
    native = Native(args.native, replay=True, mixed=True, sdnn=True)
    runs, pins, pack_setup = [], {}, None
    try:
        native.open(grants)
        for view, raw in ((x, values["x"]), (arena, storage)):
            native.allocate(args.pd, view.allocation, view.size)
            native.upload(view, raw)
        for kernel, catalog, engine in pin_sources:
            descriptor, image = catalog[kernel.symbol]
            pins[kernel.symbol] = descriptor["sha256"]
            native.bind(args.pd, kernel, descriptor, image, engine=engine)
        for graph in graphs.values():
            native.prevalidate(graph)
        if args.product_only:
            native.prevalidate(pack_graph)
            pack_setup = execute_graph(native, pack_graph)
            check((native.download(codes), native.download(metadata)) == expected_pack, "shared prepack bytes")

        for index, (phase, pair, arm) in enumerate(order):
            native.upload(output, b"\xa5" * output.size)
            if not args.product_only and phase == "verify":
                native.upload(codes, b"\xa5" * codes.size)
                native.upload(metadata, b"\xa5" * metadata.size)
            timing = execute_graph(native, graphs[arm])
            actual = native.download(output)
            (args.out / f"run-{index:03}.f32").write_bytes(actual)
            observation = dict(run=index, phase=phase, pair=pair, arm=arm, **timing,
                               output_sha256=digest(actual), bitwise=actual == values["expected"])
            (args.out / f"run-{index:03}.json").write_text(json.dumps(observation), encoding="ascii")
            runs.append(observation)
            check(observation["bitwise"], "EW complete output or pitch gap changed")
            check((native.download(codes), native.download(metadata)) == expected_pack, "EW activation bytes or status")
            check(all(native.download(view) == GUARD for view in guards), "EW comparison canary changed")
        for view, key in ((x, "x"), (w, "w"), (s, "s")):
            check(native.download(view) == values[key], "EW immutable input changed")
    finally:
        if native.session:
            check(native.close() == 0 and not native.session, "live EW owner after close")

    report = dict(schema="k2rt.hpc.ew.v1", pd=args.pd, fixture=spec, native=args.native_sha256, grant_sha256=grant_hash,
                  images=pins, arena_bytes=arena.size, x_bytes=x.size, shared_scratch_bytes=codes.size + metadata.size,
                  runs=runs, guards=len(guards), pairs=args.pairs, reverse=args.reverse, product_only=args.product_only,
                  pack_setup=pack_setup, pack_module=args.pack_module)
    (args.out / "report.json").write_text(json.dumps(report, allow_nan=False), encoding="ascii")
    print(json.dumps(dict(event="hpc_ew_product_pass", pd=args.pd, runs=len(runs), product_only=args.product_only)), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for item in ("native", "grants", "four-images", "ew-images", "data", "out"):
        cli.add_argument("--" + item, type=Path, required=True)
    cli.add_argument("--native-sha256", required=True)
    cli.add_argument("--pd", type=int, choices=(0, 1), required=True)
    cli.add_argument("--pairs", type=int, default=0)
    cli.add_argument("--reverse", action="store_true")
    cli.add_argument("--product-only", action="store_true")
    cli.add_argument("--pack-module", default="tensor.kl1_hpc_four.contract")
    cli.add_argument("--pack-images", type=Path)
    run(cli.parse_args())
