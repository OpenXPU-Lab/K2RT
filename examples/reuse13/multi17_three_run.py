# SPDX-License-Identifier: Apache-2.0
"""Measure the independent third activation digit on the same two-token SDNN graph."""

from argparse import ArgumentParser
import json
from math import ldexp
from pathlib import Path
from statistics import median
from struct import unpack
from time import perf_counter_ns

from compiler.v04 import multi17, multi17_three
from compiler.v04.packed_graph import GUARD
from compiler.v04.packed_residual15 import combine, f32
from compiler.v04.stream16 import prepare_stream_weights
from examples.reuse13.flash15.deep_fixture import reference
from examples.reuse13.flash15.residual_probe import error
from examples.reuse13.multi17_run import NO_ACTIVITY, digest, make_fixture, parse_grants, prepare, require, result_bytes
from runtime.native import Native, counter_delta


ARMS = {"pairs": 2, "three": 2}
ORDER = ("pairs", "three", "three", "pairs") * 2
IMPLEMENTATIONS = {"pairs": multi17, "three": multi17_three}
IMAGE_PINS = {f"{arm}_{name}": (kernel, module.IMAGE_PINS[name]) for arm, module in IMPLEMENTATIONS.items()
              for name, kernel in (("pack", module.PACK), ("product", module.PRODUCT))}


def three_reference(matrix, activation):
    """Fold each digit's K32 FP32 products before adding its positional scale."""
    tiles = []
    for first in range(0, matrix.k, 1024):
        digits, exponent = multi17_three.positional(activation[first:first + 1024])
        groups = tuple(tuple(digit[g:g + 32] for digit in digits) for g in range(0, 1024, 32))
        tiles.append((groups, exponent))
    blocks = matrix.items()
    result = []
    for _ in range(matrix.n):
        output = 0.0
        for index, (groups, exponent) in enumerate(tiles):
            hi, lo, third = 0.0, 0.0, 0.0
            for d0, d1, d2 in groups:
                i, j, a, b, scale = next(blocks)
                hi = f32(hi + f32((d0[i] * a + d0[j] * b) * scale))
                lo = f32(lo + f32((d1[i] * a + d1[j] * b) * scale))
                third = f32(third + f32((d2[i] * a + d2[j] * b) * scale))
            partial = f32(combine(hi, lo, exponent) + ldexp(third, exponent - 14))
            output = partial if not index else f32(output + partial)
        result.append(output)
    return tuple(result)


def run(args):
    require(digest(args.native.read_bytes()) == args.native_sha256, "three-digit provider identity")
    grants, _ = parse_grants(args.grants, {args.pd})
    images = {name: (args.images / (name + ".bin")).read_bytes() for name in IMAGE_PINS}
    require(all(digest(image) == IMAGE_PINS[name][1] for name, image in images.items()), "three-digit admitted images")
    rows, k, n, pitch = args.rows, args.k, args.n, args.pitch
    groups = k // 32
    require(k == 32 * groups, "three-digit K32 depth")
    multi17_three.product_spans((2, n, groups, pitch))
    x, matrix = make_fixture(rows, k, n, args.fixture + "-digits")
    tokens = unpack(f"<{rows * k}f", x)
    values = tuple(tokens[i:i + k] for i in range(0, len(tokens), k))
    exact, dual = zip(*(reference(matrix, row, row) for row in values), strict=True)
    triple = tuple(three_reference(matrix, row) for row in values)
    wanted = {arm: result_bytes(result, n, pitch) for arm, result in (("pairs", dual), ("three", triple))}
    metrics = {arm: [error(p, f) for p, f in zip(result, exact, strict=True)]
               for arm, result in (("pairs", dual), ("three", triple))}
    require(all(m["relative_l2"] <= .001 for m in metrics["three"]), "three-digit Float64 gate")
    weight = prepare_stream_weights(matrix.ggml(), n, k, 16)
    source, arena, storage, guards, graphs, views = prepare(args.pd, rows, k, n, pitch, weight,
                                                            arms=ARMS, implementations=IMPLEMENTATIONS)
    native = Native(args.native, replay=True, mixed=True, sdnn=True)
    args.out.mkdir(parents=True)
    runs = []
    try:
        native.open(grants)
        for view, raw in ((source, x), (arena, bytes(storage))):
            native.allocate(args.pd, view.allocation, view.size)
            native.upload(view, raw)
        for name, (kernel, pin) in IMAGE_PINS.items():
            native.bind(args.pd, kernel, dict(sha256=pin, pc=0), images[name], engine="cl" if name.endswith("pack") else "sdnn")
        for graph in graphs.values():
            native.prevalidate(graph)
        for i, arm in enumerate(ORDER):
            graph = graphs[arm]
            before = native.report()
            start = perf_counter_ns()
            native.execute(graph)
            elapsed = perf_counter_ns() - start
            after = native.report()
            delta = counter_delta(before, after)
            require(delta["launches"] == delta["launch_attempts"] == len(graph) - 1 and delta["waits"] == 1
                    and all(delta[key] == 0 for key in NO_ACTIVITY)
                    and not any(after[key] for key in ("failed", "pending_mask", "ambiguous_mask")), "three-digit retirement")
            output, chunks = views[arm]
            for count, src, codes, status, _ in chunks:
                a, meta = IMPLEMENTATIONS[arm].packed_reference(x[src.offset:src.offset + src.size], count, groups)
                require(native.download(codes) == a and native.download(status) == meta, "three-digit encoded bytes or state")
            require(all(native.download(view) == GUARD for view in guards), "three-digit guard changed")
            raw = native.download(output)
            row = dict(arm=arm, elapsed_ns=elapsed, counters=delta, bitwise=raw == wanted[arm], output_sha256=digest(raw))
            runs.append(row)
            (args.out / f"output-{i}.f32").write_bytes(raw)
            (args.out / f"observation-{i}.json").write_text(json.dumps(row), encoding="ascii")
            require(row["bitwise"], f"three-digit {arm} differed from its ordered CPU projection")
        require(native.download(source) == x, "three-digit input was modified")
    finally:
        if native.session:
            require(native.close() == 0 and not native.session, "three-digit owner retained")
    return dict(event="multi17_three_pass", pd=args.pd, shape=[rows, k, n, pitch], fixture=args.fixture,
                images={name: pin for name, (_, pin) in IMAGE_PINS.items()}, arena_bytes=arena.size, runs=runs,
                median_ns={arm: median(row["elapsed_ns"] for row in runs if row["arm"] == arm) for arm in ARMS},
                fp64_per_arm=metrics, synthetic_nonzero_positions_per_k32=2)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("native", "grants", "images", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--native-sha256", required=True)
    cli.add_argument("--pd", type=int, choices=(0, 1), default=0)
    cli.add_argument("--rows", type=int, choices=(2, 4, 6), required=True)
    cli.add_argument("--k", type=int, required=True)
    cli.add_argument("--n", type=int, required=True)
    cli.add_argument("--pitch", type=int, required=True)
    cli.add_argument("--fixture", choices=("smoke", "model", "holdout"), required=True)
    args = cli.parse_args()
    result = run(args)
    (args.out / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="ascii")
    print(json.dumps(result), flush=True)
