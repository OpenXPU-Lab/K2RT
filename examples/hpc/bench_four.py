# SPDX-License-Identifier: Apache-2.0
"""Guarded same-arithmetic component comparison for three signed activation digits.

The optional control is compiler.v04.multi17_three from the matching W17
checkout. All measurement and upload code uses the existing K2RT owner.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from struct import pack
from time import perf_counter_ns

from compiler.v04.commands import View, Wait
from compiler.v04.packed_graph import GUARD
from examples.kl1_v04.harness import parse_grants
from runtime.native import Native, counter_delta
from tensor.kl1_hpc_four import contract as quad


def digest(data):
    return sha256(data).hexdigest()


def check(valid, label):
    if not valid:
        raise ValueError(label)


def schedule(pairs, reverse=False, negative=False, only=False):
    if type(pairs) is not int or not 0 <= pairs <= 100:
        raise ValueError("pair count")
    if only and pairs:
        raise ValueError("paired measurements require a control")
    arms = ("four",) if only else (("four", "two") if reverse else ("two", "four"))
    for arm in arms:
        yield "verify", 0, arm
    if negative:
        yield "reject", 0, "four"
    if pairs:
        for arm in reversed(arms):
            yield "warmup", 0, arm
        for i in range(pairs):
            for arm in (arms if i % 2 == 0 else reversed(arms)):
                yield "timed", i + 1, arm


def images_for(only, native_rounding=False):
    candidate = quad
    if native_rounding:
        from tensor.kl1_hpc_exact import quad as candidate
    modules = {"four": (4, candidate)}
    if not only:
        from compiler.v04 import multi17_three
        modules["two"] = (2, multi17_three)
    return modules


def prepare(pd, spec, values, modules):
    m, n, g, pitch = spec["shape"]
    check(m == 4 and pd in (0, 1), "owner or token count")
    x, w, s = (values[k] for k in ("x", "w", "s"))
    _, wb, sb, _, yb = quad.product_spans((m, n, g, pitch))
    check((len(x), len(w), len(s)) == (m * g * 128, wb, sb), "operand extents")
    source = View(pd, 0, 0, len(x))
    storage = bytearray()
    guards = []

    def reserve(size, data=None):
        check(size > 0 and size % 64 == 0, "alignment")
        guards.append(View(pd, 1, len(storage), len(GUARD)))
        storage.extend(GUARD)
        view = View(pd, 1, len(storage), size)
        storage.extend(b"\xa5" * size if data is None else data)
        guards.append(View(pd, 1, len(storage), len(GUARD)))
        storage.extend(GUARD)
        return view

    weights, scales = reserve(wb, w), reserve(sb, s)
    arenas, graphs = {}, {}
    for arm, (width, module) in modules.items():
        output = reserve(yb)
        slices = []
        xb, ab, mb = module.pack_spans((width, g))
        for t in range(0, m, width):
            src = View(pd, 0, t * g * 128, xb)
            y = View(pd, 1, output.offset + t * pitch * 4, ((width - 1) * pitch + n) * 4)
            slices.append((src, reserve(ab), reserve(mb), y))
        arenas[arm] = (output, slices)
    arena = View(pd, 1, 0, len(storage))
    check(arena.size + source.size < 128 << 20, "component budget")
    caps = {(pd, 0): source.size, (pd, 1): arena.size}
    for arm, (width, module) in modules.items():
        ops = []
        for src, codes, meta, y in arenas[arm][1]:
            ops.extend(module.lower_multi(pd, src, codes, meta, weights, scales, y, (width, n, g, pitch), caps))
        graphs[arm] = (*ops, Wait(pd))
    return (source, arena, weights, scales), bytes(storage), guards, graphs, arenas


def run(args):
    check(digest(args.native.read_bytes()) == args.native_sha256, "native identity")
    grants, _ = parse_grants(args.grants, {args.pd})
    spec = json.loads((args.data / "case.json").read_bytes())
    m, n, groups, pitch = spec["shape"]
    values = {k: (args.data / (k + ".bin")).read_bytes() for k in ("x", "w", "s", "expected")}
    check(all(digest(v) == spec["sha256"][k] for k, v in values.items()), "fixture identity")
    modules = images_for(args.only, args.native_rounding)
    slots, storage, guards, graphs, buffers = prepare(args.pd, spec, values, modules)
    x, arena, w, s = slots
    check(len(values["expected"]) == buffers["four"][0].size, "pitched output extent")
    fault = bytearray(values["x"])
    fault[groups * 128:groups * 128 + 4] = pack("<f", float("inf"))
    zeros = bytearray(values["expected"])
    zeros[pitch * 4:(pitch + n) * 4] = bytes(n * 4)
    normal = values["x"]
    args.out.mkdir(parents=True)
    obs = []
    native = Native(args.native, replay=True, mixed=True, sdnn=True)
    pins = {}
    cached = {}
    for arm, (width, module) in modules.items():
        for bad, raw in ((False, normal), (True, bytes(fault))):
            cached[arm, bad] = [module.packed_reference(raw[v.offset:v.offset + v.size], width, groups)
                                for v, _, _, _ in buffers[arm][1]]
    try:
        native.open(grants)
        for view, raw in ((x, normal), (arena, storage)):
            native.allocate(args.pd, view.allocation, view.size)
            native.upload(view, raw)
        for arm, (_, module) in modules.items():
            catalog = module.catalog(args.images / arm)
            for kernel in (module.PACK, module.PRODUCT):
                info, blob = catalog[kernel.symbol]
                pins[kernel.symbol] = info["sha256"]
                native.bind(args.pd, kernel, info, blob, engine=module.engines()[kernel.symbol])
        for graph in graphs.values():
            native.prevalidate(graph)
        for run_id, (phase, pair, arm) in enumerate(schedule(args.pairs, args.reverse, args.negative, args.only)):
            bad = phase == "reject"
            graph = graphs[arm]
            output, slices = buffers[arm]
            # Re-poison each arm outside the interval so a previous matching output cannot pass.
            if bad:
                native.upload(x, bytes(fault))
            native.upload(output, b"\xa5" * output.size)
            if args.native_rounding or phase in ("verify", "reject"):
                for _, a, meta, _ in slices:
                    native.upload(a, b"\xa5" * a.size)
                    native.upload(meta, b"\xa5" * meta.size)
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
                  and not any(after[key] for key in ("failed", "pending_mask", "ambiguous_mask")), "retirement")
            got = native.download(output)
            path = args.out / f"run-{run_id:03}.f32"
            path.write_bytes(got)
            reference = zeros if bad else values["expected"]
            record = dict(run=run_id, arm=arm, phase=phase, pair=pair, start_ns=start, stop_ns=stop,
                          elapsed_ns=stop-start, counters=counts, bitwise=got == reference,
                          output_sha256=digest(got))
            obs.append(record)
            (args.out / f"run-{run_id:03}.json").write_text(json.dumps(record), encoding="ascii")
            if got != reference:
                offset = next(i for i, (a, b) in enumerate(zip(got, reference)) if a != b) // 4
                raise ValueError(f"output word {offset} mismatch {got[4*offset:4*offset+4].hex()} expected "
                                 f"{reference[4*offset:4*offset+4].hex()}")
            for (src, a, meta, _), (ref_a, ref_meta) in zip(slices, cached[arm, bad], strict=True):
                check(native.download(a) == ref_a and native.download(meta) == ref_meta, "codes and metadata")
            check(all(native.download(v) == GUARD for v in guards), "canary changed")
            if bad:
                native.upload(x, normal)
        for view, expected in ((x, normal), (w, values["w"]), (s, values["s"])):
            check(native.download(view) == expected, "immutable input changed")
    finally:
        if native.session:
            check(native.close() == 0 and not native.session, "live provider after close")
    report = dict(schema="k2rt.hpc.four.v1", pd=args.pd, fixture=spec, native=args.native_sha256, images=pins,
                  arena_bytes=arena.size, x_bytes=x.size, weight_bytes=w.size + s.size, runs=obs,
                  arm_scratch_bytes={arm: sum(a.size + meta.size for _, a, meta, _ in buf[1])
                                     for arm, buf in buffers.items()},
                  timing="perf_counter_ns, resident x/w/s -> CL pack + SDNN product + one trailing wait",
                  guards=len(guards), negative=args.negative, pairs=args.pairs, reverse=args.reverse,
                  native_rounding=args.native_rounding)
    (args.out / "report.json").write_text(json.dumps(report, allow_nan=False), encoding="ascii")
    print(json.dumps({"event": "hpc_four_pass", "pd": args.pd, "runs": len(obs)}), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for item in ("native", "grants", "images", "data", "out"):
        cli.add_argument("--" + item, type=Path, required=True)
    cli.add_argument("--native-sha256", required=True)
    cli.add_argument("--pd", type=int, choices=(0, 1), required=True)
    cli.add_argument("--pairs", type=int, default=0)
    cli.add_argument("--negative", action="store_true")
    cli.add_argument("--reverse", action="store_true")
    cli.add_argument("--only", action="store_true")
    cli.add_argument("--native-rounding", action="store_true")
    run(cli.parse_args())
