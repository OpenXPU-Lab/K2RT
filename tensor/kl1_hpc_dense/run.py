# SPDX-License-Identifier: Apache-2.0
"""Check dense SDNN partials, the CL epilogue or the complete resident path."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter_ns

from compiler.v04.commands import View, Wait
from compiler.v04.packed_graph import GUARD
from examples.kl1_v04.harness import parse_grants
from runtime.native import Native, counter_delta

from .contract import FINISH, PRODUCT, finish_spans, lower, pack_spans, product_spans


KEYS = ("a", "w", "s", "meta", "partial", "expected")


def digest(raw):
    return sha256(raw).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def setup(pd, shape, buffers, mode):
    m, n, g, _ = shape
    a, w, s, partial = product_spans((m, n, g))
    _, meta, out = finish_spans(shape)
    check(tuple(len(buffers[name]) for name in KEYS) == (a, w, s, meta, partial, out), "dense scratch extents")
    records = bytearray()
    guards, views = [], {}
    for key in KEYS:
        guards.append(View(pd, 0, len(records), len(GUARD)))
        records.extend(GUARD)
        raw = buffers[key]
        views[key] = View(pd, 0, len(records), len(raw))
        if key == "expected" or (key == "partial" and mode != "finish"):
            raw = b"\xa5" * len(raw)
        records.extend(raw)
    guards.append(View(pd, 0, len(records), len(GUARD)))
    records.extend(GUARD)
    arena = View(pd, 0, 0, len(records))
    product, finish = lower(pd, *(views[key] for key in KEYS), shape, {(pd, 0): arena.size})
    graph = {"product": (product,), "finish": (finish,), "full": (product, finish)}[mode]
    return arena, bytes(records), guards, views, (*graph, Wait(pd))


def first_difference(actual, expected):
    return next((i // 4 for i, (a, b) in enumerate(zip(actual, expected, strict=True)) if a != b), None)


def run(args):
    check(digest(args.native.read_bytes()) == args.native_sha256, "dense native identity")
    grants, grant_sha = parse_grants(args.grants, {args.pd})
    admission = json.loads(args.proof.read_bytes())
    spec = json.loads((args.data / "case.json").read_bytes())
    shape = tuple(spec["shape"])
    check(list(shape) in [case["shape"] for case in admission["cases"]], "dense launch is outside the shape proof")
    values = {key: (args.data / f"{key}.bin").read_bytes() for key in KEYS}
    check(all(digest(data) == spec["sha256"][key] for key, data in values.items()), "dense fixture identity")
    _, _, metadata = pack_spans((shape[0], shape[2]))
    check(len(values["meta"]) == metadata, "dense metadata extent")
    arena, storage, guards, views, graph = setup(args.pd, shape, values, args.mode)
    args.out.mkdir(parents=True)
    native = Native(args.native, replay=True, mixed=True, sdnn=True)
    images = {}
    try:
        native.open(grants)
        native.allocate(args.pd, arena.allocation, arena.size)
        native.upload(arena, storage)
        for name, kernel, engine in (("product", PRODUCT, "sdnn"), ("finish", FINISH, "cl")):
            if not any(getattr(op, "kernel", None) == kernel for op in graph):
                continue
            image = (args.images / f"{name}.bin").read_bytes()
            identity = admission["images"][name]["bin"]
            check(digest(image) == identity, "dense linked image identity")
            native.bind(args.pd, kernel, dict(pc=0, sha256=identity), image, engine=engine)
            images[kernel.symbol] = identity
        native.prevalidate(graph)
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
              and not any(after[key] for key in ("failed", "pending_mask", "ambiguous_mask")), "dense graph retirement")
        readbacks = {}
        for name, filename in (("partial", "partial.f32"), ("expected", "output.f32")):
            observed = native.download(views[name])
            (args.out / filename).write_bytes(observed)
            expected = b"\xa5" * len(observed) if name == "expected" and args.mode == "product" else values[name]
            readbacks[name] = dict(sha256=digest(observed), first_diff_word=first_difference(observed, expected))
        guards_intact = all(native.download(view) == GUARD for view in guards)
        inputs_intact = all(native.download(views[name]) == values[name] for name in ("a", "w", "s", "meta"))
    finally:
        if native.session:
            check(native.close() == 0 and not native.session, "live dense owner after close")
    report = dict(schema="k2rt.hpc.dense.diag.v1", shape=shape, mode=args.mode, pd=args.pd, fixture=spec,
                  proof_sha256=digest(args.proof.read_bytes()), images=images, grant_sha256=grant_sha,
                  readbacks=readbacks, guards_intact=guards_intact, inputs_intact=inputs_intact,
                  elapsed_ns=stop-start, start_ns=start, stop_ns=stop, counters=counts)
    (args.out / "report.json").write_text(json.dumps(report, allow_nan=False), encoding="ascii")
    check(guards_intact and inputs_intact, "dense input or guard changed")
    check(all(result["first_diff_word"] is None for result in readbacks.values()), "dense output or partial differs")
    print(json.dumps(dict(event="hpc_dense_pass", pd=args.pd, mode=args.mode, shape=shape)), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("native", "grants", "images", "data", "proof", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--native-sha256", required=True)
    cli.add_argument("--pd", type=int, choices=(0, 1), required=True)
    cli.add_argument("--mode", choices=("product", "finish", "full"), default="full")
    run(cli.parse_args())
