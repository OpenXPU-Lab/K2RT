# SPDX-License-Identifier: Apache-2.0
"""Compare fused long-K stream16 with the existing sliced paired projection."""

from argparse import ArgumentParser
from hashlib import sha256, shake_256
import json
from pathlib import Path
from statistics import median
from struct import pack, unpack
from time import perf_counter_ns

from compiler.v04.commands import View, Wait
from compiler.v04.packed_graph import GUARD
from compiler.v04.paired_tiles15 import compile_projection
from compiler.v04.stream16 import lower_stream, packed_reference, prepare_stream_weights, product_spans
from examples.kl1_v04.harness import parse_grants
from examples.reuse13.flash14 import require
from examples.reuse13.flash15.__main__ import NO_ACTIVITY
from examples.reuse13.flash15.deep_fixture import Matrix, reference
from examples.reuse13.flash15.deep_run import BINDINGS, IMAGE_SHA256
from examples.reuse13.flash15.residual_probe import error
from runtime.native import Native, counter_delta


STREAM_PINS = dict(pack="ab449b62ad617ba55774ae3ca2431c134b2b0fd7a3488b0371cdeb3c9ba661ce",
                   product="f5f3bf1adbc71b5a6c0b8dab7ab6346f9641708f7520e7a23046058259ab7eb1")
ORDER = ("sliced", "stream", "stream", "sliced")
WIDTHS = (512, 2048, 3840, 4096, 6144)


def digest(raw):
    return sha256(raw).hexdigest()


def fixture(k, n, mode):
    require(k in (2048, 6144) and n in WIDTHS and mode in (16, 18), "stream16 component fixture scope")
    data = shake_256(f"stream16/x/{k}".encode()).digest(k * 2)
    x = pack(f"<{k}f", *(v / 32768 for v in unpack(f"<{k}h", data)))
    seed = f"stream16/weight/{k}/{n}".encode()
    return x, Matrix(k, n, mode, shake_256(seed).digest(k // 32 * n * 4))


def stream_plan(source, weights):
    groups = weights.groups
    n = weights.physical_n
    shape = n, groups, weights.mode, 0
    code_bytes, _, _, meta_bytes, y_bytes = product_spans(shape)
    blob = bytearray()
    guards = []

    def take(data):
        start = len(blob)
        guards.extend((View(source.owner, 2, start, len(GUARD)),
                       View(source.owner, 2, start + len(GUARD) + len(data), len(GUARD))))
        blob.extend(GUARD)
        blob.extend(data)
        blob.extend(GUARD)
        return View(source.owner, 2, start + len(GUARD), len(data))

    a = take(bytes([0xa5]) * code_bytes)
    w = take(weights.codes)
    s = take(weights.scales)
    meta = take(bytes([0xa5]) * meta_bytes)
    output = take(bytes([0xa5]) * y_bytes)
    whole = View(source.owner, 2, 0, len(blob))
    capacities = {(source.owner, source.allocation): source.size, (source.owner, 2): whole.size}
    graph = lower_stream(source.owner, source, a, meta, w, s, output, shape, capacities)
    return graph, whole, bytes(blob), output, guards, a, meta


def run(args):
    require(digest(args.native.read_bytes()) == args.native_sha256, "stream16 provider identity")
    grants, _ = parse_grants(args.grants, {args.pd})
    pins = dict(IMAGE_SHA256, **STREAM_PINS)
    images = {name: (args.images / (name + ".bin")).read_bytes() for name in pins}
    require({name: digest(raw) for name, raw in images.items()} == pins, "stream16 admitted images")
    x, model = fixture(args.k, args.n, args.mode)
    raw = model.ggml()
    source = View(args.pd, 0, 0, len(x))
    base = compile_projection(source, 1, 1, args.k, args.n, args.mode, raw)
    weights = prepare_stream_weights(raw, args.n, args.k, args.mode)
    stream, arena, initial, output, guards, a, meta = stream_plan(source, weights)
    values = unpack(f"<{args.k}f", x)
    exact, paired = reference(model, values, values)
    wanted = pack(f"<{args.n}f", *paired)
    packed, records = packed_reference(x, weights.groups)

    graphs = {"sliced": (*base.commands, Wait(args.pd)), "stream": (*stream, Wait(args.pd))}
    names = dict(BINDINGS, pack=("k2rt_stream16_pack", "cl"), product=("k2rt_stream16_product", "sdnn"))
    kernels = {op.kernel.symbol: op.kernel for op in (*base.commands, *stream)}
    runs = []
    args.out.mkdir(parents=True)
    native = Native(args.native, replay=True, mixed=True, sdnn=True)
    try:
        native.open(grants)
        for view, data in ((source, x), (base.arena, base.initial), (arena, initial)):
            native.allocate(args.pd, view.allocation, view.size)
            native.upload(view, data)
        for name, (symbol, engine) in names.items():
            native.bind(args.pd, kernels[symbol], dict(sha256=pins[name], pc=0), images[name], engine=engine)
        for graph in graphs.values():
            native.prevalidate(graph)
        for index, arm in enumerate(ORDER):
            graph = graphs[arm]
            before = native.report()
            start = perf_counter_ns()
            native.execute(graph)
            elapsed = perf_counter_ns() - start
            after = native.report()
            delta = counter_delta(before, after)
            require(delta["launches"] == delta["launch_attempts"] == len(graph) - 1 and delta["waits"] == 1
                    and all(delta[key] == 0 for key in NO_ACTIVITY)
                    and not any(after[key] for key in ("pending_mask", "ambiguous_mask", "failed")), "stream16 retirement")
            if arm == "sliced":
                base.check(native.download)
                r = native.download(base.output)
            else:
                require(all(native.download(guard) == GUARD for guard in guards), "stream16 guard changed")
                require(native.download(meta) == records, "stream16 activation metadata or invalid flag")
                require(native.download(a) == packed, "stream16 compact activation bytes")
                r = native.download(output)
            actual = unpack(f"<{args.n}f", r)
            metrics = error(actual, exact)
            runs.append(dict(arm=arm, elapsed_ns=elapsed, counters=delta, output_sha256=digest(r), vs_float64=metrics,
                             vs_slices=error(actual, paired), bitwise_slices=r == wanted))
            (args.out / f"output-{index}.f32").write_bytes(r)
            (args.out / f"observation-{index}.json").write_text(json.dumps(runs[-1], indent=2), encoding="ascii")
            require(r == wanted and metrics["relative_l2"] <= 0.001, f"stream16 {arm} slice order or Float64 tolerance")
        require(native.download(source) == x, "stream16 FP32 input changed")
    finally:
        if native.session:
            require(native.close() == 0 and not native.session, "stream16 owner retained")
    timings = {arm: median(row["elapsed_ns"] for row in runs if row["arm"] == arm) for arm in graphs}
    return dict(event="stream16_pass", shape=[1, args.k, args.n], mode=args.mode, pd=args.pd, runs=runs,
                median_ns=timings, images=pins, synthetic_nonzero_positions_per_k32=2,
                arena_bytes=dict(sliced=base.arena.size, stream=arena.size))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("native", "grants", "images", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--native-sha256", required=True)
    cli.add_argument("--pd", type=int, choices=(0, 1), default=0)
    cli.add_argument("--k", required=True, type=int, choices=(2048, 6144))
    cli.add_argument("--n", required=True, type=int, choices=WIDTHS)
    cli.add_argument("--mode", type=int, choices=(16, 18), default=16)
    args = cli.parse_args()
    report = json.dumps(run(args), indent=2)
    (args.out / "report.json").write_text(report + "\n", encoding="ascii")
    print(json.dumps(json.loads(report)), flush=True)
