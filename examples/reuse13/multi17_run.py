# SPDX-License-Identifier: Apache-2.0
"""Compare single-row, two-row and four-row native SDNN on the same resident operands."""

from argparse import ArgumentParser
from hashlib import shake_256
import json
from pathlib import Path
from statistics import median
from struct import pack, unpack
from time import perf_counter_ns

from compiler.v04 import multi17, stream16
from compiler.v04.commands import View, Wait
from compiler.v04.packed_graph import GUARD
from examples.kl1_v04.harness import parse_grants
from examples.reuse13.flash14 import require
from examples.reuse13.flash15.__main__ import NO_ACTIVITY
from examples.reuse13.flash15.deep_fixture import Matrix, reference
from examples.reuse13.flash15.residual_probe import error
from examples.reuse13.stream16_run import STREAM_PINS, digest
from runtime.native import Native, counter_delta


ARMS = {"single": 1, "pairs": 2, "quad": 4}
ORDER = tuple(arm for sequence in (("single", "pairs", "quad"), ("pairs", "quad", "single"), ("quad", "single", "pairs"))
              for arm in (*sequence, *reversed(sequence)))
IMAGE_PINS = {f"{prefix}_{name}": (kernel, pins[name]) for prefix, module, pins in (
                  ("row", stream16, STREAM_PINS), ("multi", multi17, multi17.IMAGE_PINS))
              for name, kernel in (("pack", module.PACK), ("product", module.PRODUCT))
              }
SENTINEL = b"\xa5"


def tiles(rows, width):
    offset = 0
    while offset < rows:
        take = max(count for count in ARMS.values() if count <= min(width, rows - offset))
        yield offset, take
        offset += take


def case_launches(rows, order=ORDER, *, negative=False):
    return sum(2 * sum(1 for _ in tiles(rows, ARMS[arm])) for arm in order) + (
        2 * sum(1 for _ in tiles(rows, ARMS["quad"])) if negative else 0)


def make_fixture(rows, k, n, fixture):
    key = f"multi17/{fixture}/{rows}/{k}/{n}".encode()
    random = shake_256(key + b"/fp32").digest(2 * rows * k)
    scale = lambda i: 2.0 ** (((i // k) * 3 + i % k // 1024) % 9 - 4)
    x = pack(f"<{rows * k}f", *(v * scale(i) / 32768 for i, v in enumerate(unpack(f"<{rows * k}h", random))))
    w = Matrix(k, n, 16, shake_256(key + b"/q8").digest(k // 32 * n * 4))
    return x, w


def result_bytes(rows, n, pitch):
    stride = SENTINEL * ((pitch - n) * 4)
    return stride.join(pack(f"<{n}f", *row) for row in rows)


def prepare(pd, rows, k, n, pitch, weight, *, arms=ARMS, implementations=None):
    source = View(pd, 0, 0, rows * k * 4)
    guards, storage = [], bytearray()

    def reserve(size, raw=None):
        start = len(storage)
        guards.extend((View(pd, 1, start, len(GUARD)), View(pd, 1, start + len(GUARD) + size, len(GUARD))))
        storage.extend(GUARD)
        storage.extend(SENTINEL * size if raw is None else raw)
        storage.extend(GUARD)
        return View(pd, 1, start + len(GUARD), size)

    groups = k // 32
    weights, scales = (reserve(len(v), v) for v in (weight.codes, weight.scales))
    implementations = implementations or {}
    views = {}
    for arm, width in arms.items():
        output = reserve(((rows - 1) * pitch + n) * 4)
        chunks = []
        for first, count in tiles(rows, width):
            module = stream16 if count == 1 else implementations.get(arm, multi17)
            cfg = (groups,) if count == 1 else (count, groups)
            x_len, code_len, meta_len = module.pack_spans(cfg)
            x = View(pd, 0, first * k * 4, x_len)
            y = View(pd, 1, output.offset + first * pitch * 4, ((count - 1) * pitch + n) * 4)
            chunks.append((count, x, reserve(code_len), reserve(meta_len), y))
        views[arm] = output, chunks

    arena = View(pd, 1, 0, len(storage))
    caps = {(pd, 0): source.size, (pd, 1): arena.size}
    graphs = {}
    for arm, (_, chunks) in views.items():
        commands = []
        for count, x, a, meta, y in chunks:
            if count == 1:
                commands.extend(stream16.lower_stream(pd, x, a, meta, weights, scales, y, (n, groups, 16, 0), caps))
            else:
                module = implementations.get(arm, multi17)
                commands.extend(module.lower_multi(pd, x, a, meta, weights, scales, y, (count, n, groups, pitch), caps))
        graphs[arm] = (*commands, Wait(pd))
    return source, arena, storage, guards, graphs, views


def expected_encoding(raw, count, groups):
    if count > 1:
        return multi17.packed_reference(raw, count, groups)
    try:
        return stream16.packed_reference(raw, groups)
    except ValueError:
        # The paired row oracle handles valid slices independently of invalid neighbours.
        padded, meta = multi17.packed_reference(raw + bytes(len(raw)), 2, groups)
        codes = bytearray(stream16.pack_spans((groups,))[1])
        for g in range(groups):
            codes[g * 128:g * 128 + 64] = padded[g * 128:g * 128 + 64]
        return bytes(codes), meta[:groups // 32 * 64]


def run(args):
    require(digest(args.native.read_bytes()) == args.native_sha256, "multi17 provider identity")
    grants, _ = parse_grants(args.grants, {args.pd})
    images = {name: (args.images / (name + ".bin")).read_bytes() for name in IMAGE_PINS}
    require(all(digest(image) == IMAGE_PINS[name][1] for name, image in images.items()), "multi17 admitted image identity")
    rows, k, n, pitch = args.rows, args.k, args.n, args.pitch
    require(rows in (4, 7), "multi17 component request extent")
    groups = k // 32
    require(k == 32 * groups, "multi17 K32 depth")
    multi17.product_spans((4, n, groups, pitch))
    x, model = make_fixture(rows, k, n, args.fixture)
    values = unpack(f"<{rows * k}f", x)
    exact, paired = zip(*(reference(model, values[i * k:(i + 1) * k], values[i * k:(i + 1) * k])
                          for i in range(rows)), strict=True)
    wanted = result_bytes(paired, n, pitch)
    metrics = [error(p, f) for p, f in zip(paired, exact, strict=True)]
    require(all(row["relative_l2"] <= .001 for row in metrics), "multi17 Float64 tolerance")
    weights = stream16.prepare_stream_weights(model.ggml(), n, k, 16)
    source, arena, storage, guards, graphs, views = prepare(args.pd, rows, k, n, pitch, weights)
    runtime = Native(args.native, replay=True, mixed=True, sdnn=True)
    args.out.mkdir(parents=True)
    runs = []

    def check(arm, input_data, reference_data):
        output, chunks = views[arm]
        for count, src, codes, status, _ in chunks:
            want_codes, want_meta = expected_encoding(input_data[src.offset:src.offset + src.size], count, groups)
            require(runtime.download(status) == want_meta and runtime.download(codes) == want_codes,
                    f"multi17 {arm} activation permutation or status")
        require(all(runtime.download(guard) == GUARD for guard in guards), "multi17 arena guard changed")
        raw = runtime.download(output)
        return raw, raw == reference_data

    try:
        runtime.open(grants)
        for view, raw in ((source, x), (arena, bytes(storage))):
            runtime.allocate(args.pd, view.allocation, view.size)
            runtime.upload(view, raw)
        for name, (kernel, pin) in IMAGE_PINS.items():
            engine = "cl" if name.endswith("pack") else "sdnn"
            runtime.bind(args.pd, kernel, dict(sha256=pin, pc=0), images[name], engine=engine)
        for graph in graphs.values():
            runtime.prevalidate(graph)
        order = ORDER[:6] if args.quick else ORDER
        for i, arm in enumerate(order):
            graph = graphs[arm]
            before = runtime.report()
            start = perf_counter_ns()
            runtime.execute(graph)
            elapsed = perf_counter_ns() - start
            after = runtime.report()
            counters = counter_delta(before, after)
            require(counters["launches"] == counters["launch_attempts"] == len(graph) - 1 and counters["waits"] == 1
                    and all(counters[key] == 0 for key in NO_ACTIVITY)
                    and not any(after[key] for key in ("failed", "pending_mask", "ambiguous_mask")),
                    "multi17 timed resident graph did not retire")
            raw, correct = check(arm, x, wanted)
            observe = dict(arm=arm, elapsed_ns=elapsed, counters=counters, bitwise=correct, output_sha256=digest(raw))
            runs.append(observe)
            (args.out / f"output-{i}.f32").write_bytes(raw)
            (args.out / f"observation-{i}.json").write_text(json.dumps(observe), encoding="ascii")
            require(correct, f"multi17 {arm} differed from the ordered paired CPU oracle")
        require(runtime.download(source) == x, "multi17 input changed")
        if args.negative:
            fault = bytearray(x)
            fault[k * 4:k * 4 + 4] = pack("<f", float("inf"))
            negative_rows = (paired[0], (0.,) * n, *paired[2:])
            runtime.upload(source, bytes(fault))
            runtime.execute(graphs["quad"])
            raw, correct = check("quad", fault, result_bytes(negative_rows, n, pitch))
            (args.out / "negative.f32").write_bytes(raw)
            require(correct, "multi17 invalid token must fail zero without polluting valid token rows")
    finally:
        if runtime.session:
            require(runtime.close() == 0 and not runtime.session, "multi17 owner retained")
    return dict(event="multi17_pass", pd=args.pd, shape=[rows, k, n, pitch], fixture=args.fixture,
                images={name: pin for name, (_, pin) in IMAGE_PINS.items()}, arena_bytes=arena.size, runs=runs,
                median_ns={arm: median(run["elapsed_ns"] for run in runs if run["arm"] == arm) for arm in ARMS},
                fp64_per_token=metrics, negative_checked=args.negative, synthetic_nonzero_positions_per_k32=2,
                launches={arm: len(graph) - 1 for arm, graph in graphs.items()})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("native", "grants", "images", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--native-sha256", required=True)
    cli.add_argument("--pd", type=int, choices=(0, 1), default=0)
    cli.add_argument("--rows", type=int, choices=(4, 7), required=True)
    cli.add_argument("--k", type=int, required=True)
    cli.add_argument("--n", type=int, required=True)
    cli.add_argument("--pitch", type=int, required=True)
    cli.add_argument("--fixture", choices=("smoke", "model", "holdout"), required=True)
    cli.add_argument("--quick", action="store_true")
    cli.add_argument("--negative", action="store_true")
    args = cli.parse_args()
    result = run(args)
    (args.out / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="ascii")
    print(json.dumps(result), flush=True)
