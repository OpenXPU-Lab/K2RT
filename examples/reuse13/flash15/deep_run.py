# SPDX-License-Identifier: Apache-2.0
"""Compare one owner stream with a fenced boundary in a 2048–6144–2048 projection chain."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from statistics import median
from struct import pack, unpack
from time import perf_counter_ns

from compiler.v04.commands import View, Wait
from compiler.v04.paired_tiles15 import compile_projection
from examples.kl1_v04.harness import parse_grants
from examples.reuse13.flash14 import require
from runtime.native import Native, counter_delta
from runtime.program import IMAGES

from .__main__ import NO_ACTIVITY, digest
from .deep_fixture import EMBED, EXPAND, input_bytes, matrices, reference
from .residual_pins import IMAGE_PINS
from .residual_probe import error


ORDER = ("continuous", "stage-waits", "stage-waits", "continuous")
BINDINGS = dict(compact=("k2rt_block8", "sdnn"), rows=("k2rt_rows12", "cl"),
                residual_pack=("k2rt_residual15_pack", "cl"), residual_merge=("k2rt_residual15_merge", "cl"))
IMAGE_SHA256 = dict(compact=IMAGES["compact"], rows=IMAGES["rows"], **IMAGE_PINS)


def plan(pd, mode):
    source = View(pd, 0, 0, EMBED * 4)
    up, down = matrices(mode)
    first = compile_projection(source, 1, 1, up.k, up.n, mode, up.ggml())
    second = compile_projection(first.output, 2, 1, down.k, down.n, mode, down.ggml())
    return source, (first, second), (up, down)


def check_outputs(x, first, final, models, cpu):
    ref_up, pair_up, ref_down, pair_down = cpu
    device_up = unpack(f"<{EXPAND}f", first)
    device_down = unpack(f"<{EMBED}f", final)
    exact_local, pair_local = reference(models[1], device_up, device_up)
    require(first == pack(f"<{EXPAND}f", *pair_up) and final == pack(f"<{EMBED}f", *pair_local)
            and final == pack(f"<{EMBED}f", *pair_down), "deep FP32 slice order differs")
    checks = dict(up=error(device_up, ref_up), down_on_device_input=error(device_down, exact_local),
                  full=error(device_down, ref_down))
    require(all(row["relative_l2"] <= 0.001 for row in checks.values()), "deep output exceeds Float64 tolerance")
    return checks


def measure(native, pd, graph, count):
    before = native.report()
    start = perf_counter_ns()
    native.execute(graph)
    elapsed = perf_counter_ns() - start
    after = native.report()
    counters = counter_delta(before, after)
    require(counters["launches"] == counters["launch_attempts"] == count and counters["waits"] == 1
            and not any(counters[k] for k in NO_ACTIVITY)
            and not any(after[k] for k in ("failed", "pending_mask", "ambiguous_mask")), "deep graph retirement")
    return dict(pd=pd, elapsed_ns=elapsed, counters=counters)


def run(args):
    require(digest(args.native.read_bytes()) == args.native_sha256, "deep provider identity")
    grants, _ = parse_grants(args.grants, {args.pd})
    blobs = {key: (args.images / (key + ".bin")).read_bytes() for key in BINDINGS}
    require({key: digest(raw) for key, raw in blobs.items()} == IMAGE_SHA256, "deep projection images")
    source, (first, second), models = plan(args.pd, args.mode)
    x = input_bytes()
    x32 = unpack(f"<{EMBED}f", x)
    up = reference(models[0], x32, x32)
    down = reference(models[1], *up)
    cpu = *up, *down
    wait = Wait(args.pd)
    continuous = (*first.commands, *second.commands, wait)
    upstream = (*first.commands, wait)
    downstream = (*second.commands, wait)
    by_symbol = {op.kernel.symbol: op.kernel for op in first.commands}
    counts = len(first.commands), len(second.commands)
    logs, outputs = [], []
    args.out.mkdir(parents=True)
    native = Native(args.native, replay=True, mixed=True, sdnn=True)
    try:
        native.open(grants)
        native.allocate(args.pd, source.allocation, source.size)
        native.upload(source, x)
        for stage in (first, second):
            arena = stage.arena
            native.allocate(args.pd, arena.allocation, arena.size)
            native.upload(arena, stage.initial)
        for name, (symbol, engine) in BINDINGS.items():
            native.bind(args.pd, by_symbol[symbol], dict(pc=0, sha256=IMAGE_SHA256[name]), blobs[name], engine=engine)
        for graph in (continuous, upstream, downstream):
            native.prevalidate(graph)
        for mode in ORDER:
            if mode == "continuous":
                timing = {"full": measure(native, args.pd, continuous, sum(counts))}
            else:
                timing = dict(up=measure(native, args.pd, upstream, counts[0]),
                              down=measure(native, args.pd, downstream, counts[1]))
            for stage in (first, second):
                stage.check(native.download)
            data = (native.download(first.output), native.download(second.output))
            outputs.append(data)
            checks = check_outputs(x, *data, models, cpu)
            logs.append(dict(policy=mode, timing=timing, checks=checks, output_sha256=list(map(digest, data))))
        require(native.download(source) == x, "deep model input changed")
    finally:
        if native.session:
            require(native.close() == 0 and not native.session, "deep owner retained")
    require(all(sample == outputs[0] for sample in outputs), "deep stage-boundary ABBA outputs differ")
    for i, (expanded, result) in enumerate(outputs):
        (args.out / f"hidden-{i}.f32").write_bytes(expanded)
        (args.out / f"output-{i}.f32").write_bytes(result)
    durations = {mode: median(sum(entry["elapsed_ns"] for entry in row["timing"].values()) for row in logs
                              if row["policy"] == mode) for mode in ORDER}
    routes = dict(Counter(op.kernel.symbol for op in (*first.commands, *second.commands)))
    return dict(event="deep15_pass", pd=args.pd, mode=args.mode, dimensions=[EMBED, EXPAND, EMBED],
                synthetic_weights=True, images=IMAGE_SHA256, launches=list(counts), routes=routes,
                arena_bytes=[first.arena.size, second.arena.size], runs=logs, medians_ns=durations)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("native", "grants", "images", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--native-sha256", required=True)
    cli.add_argument("--pd", type=int, choices=(0, 1), default=0)
    cli.add_argument("--mode", type=int, choices=(16, 18), default=16)
    args = cli.parse_args()
    report = json.dumps(run(args), indent=2)
    (args.out / "report.json").write_text(report + "\n", encoding="ascii")
    print(json.dumps(json.loads(report)), flush=True)
