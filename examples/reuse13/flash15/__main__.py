# SPDX-License-Identifier: Apache-2.0
"""Run the full two-block FlashAttention model with an ABBA and causality controls."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from examples.reuse13.flash15.graph import CLASSES, Graph, input_bytes
from compiler.v04.commands import View
from compiler.v04.placement9 import relocate
from examples.kl1_v04.harness import parse_grants
from examples.reuse13.flash14 import IMAGE_SHA256 as FLASH_SHA256, KERNELS, LICENSE_SHA256, require
from runtime.native import Native, counter_delta
from runtime.program import IMAGES

from .oracle import check_device


IMAGE_SHA256 = dict(FLASH_SHA256, **{name: IMAGES[name] for name in ("compact", "rows", "gather")},
                    pack="44988a4e8edb2e831149f25cfc429253e1e14d1d85fc97ab66f9ccfe0c232c3b",
                    split="d9145c377d9bc9b0c953a6c30461a486b293b4e358b0f3304e6610e09dd87ff1")
ENGINES = dict({name: item[0] for name, item in KERNELS.items()},
               compact="sdnn", rows="cl", gather="cl", pack="cl", split="cl")
ORDER = (("fenced", "base"), ("continuous", "base"), ("continuous", "base"), ("fenced", "base"),
         ("continuous", "early"), ("continuous", "late"))
NO_ACTIVITY = ("h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes", "code_d2h_bytes",
               "allocations", "releases", "bindings")


def digest(data):
    return sha256(data).hexdigest()


def place(graph):
    extents = {(r.view.owner, r.view.allocation): (r.whole().size + 255) & ~255 for r in graph.regions}
    budget = {graph.pd: sum(extents.values())}
    schedules = {}
    for mode in ("fenced", "continuous"):
        commands, translate, sizes, _ = relocate(graph.schedule(mode == "fenced"), extents, budget)
        (owner, slot), = sizes
        arena = View(owner, slot, 0, sizes[owner, slot])
        current = tuple(translate(r.whole()) for r in graph.regions)
        if schedules:
            require(current == placed, "Flash15 schedules differ in storage")
        placed = current
        schedules[mode] = commands
    storage = bytearray(arena.size)
    for region, extent in zip(graph.regions, placed, strict=True):
        storage[extent.offset:extent.offset + extent.size] = region.upload()
    return schedules, translate, arena, storage


def readback(graph, translate, payload):
    def read(view):
        extent = translate(view)
        return payload[extent.offset:extent.offset + extent.size]

    for region in graph.regions:
        full = read(region.whole())
        expected = region.upload()
        start, stop = region.view.offset, region.view.offset + region.view.size
        require(full[:start] == expected[:start] and full[stop:] == expected[stop:], "Flash15 guard changed")
        if not region.mutable and region.view != graph.input:
            require(full[start:stop] == region.initial, "Flash15 immutable input changed")
    return read


def validate_causality(base, early, late):
    separate = CLASSES * 4
    require(early[-separate:] != base[-separate:], "Flash15 changed early token did not reach the last token")
    require(late[:-separate] == base[:-separate], "Flash15 changed late token leaked into earlier tokens")
    require(late[-separate:] != base[-separate:], "Flash15 late-token control did not change its own result")


def run(args):
    require(digest(args.native.read_bytes()) == args.native_sha256, "Flash15 provider identity")
    require(digest((args.images / "MIT-LICENSE").read_bytes()) == LICENSE_SHA256, "Flash15 upstream MIT terms")
    grants, _ = parse_grants(args.grants, {args.pd})
    graph = Graph(args.pd, input_bytes())
    require(set(graph.bindings) == set(IMAGE_SHA256), "Flash15 graph image set")
    binaries = {name: (args.images / (name + ".bin")).read_bytes() for name in graph.bindings}
    require({name: digest(blob) for name, blob in binaries.items()} == IMAGE_SHA256, "Flash15 admitted image identity")
    schedules, translate, arena, storage = place(graph)
    args.out.mkdir(parents=True)
    runs, logits = [], []
    native = Native(args.native, replay=True, mixed=True, sdnn=True)
    try:
        native.open(grants)
        native.allocate(arena.owner, arena.allocation, arena.size)
        for name, kernel in graph.bindings.items():
            native.bind(args.pd, kernel, dict(pc=0, sha256=IMAGE_SHA256[name]), binaries[name], engine=ENGINES[name])
        native.upload(arena, bytes(storage))
        for commands in schedules.values():
            native.prevalidate(commands)
        entry = translate(graph.input)
        for mode, variant in ORDER:
            x = input_bytes(variant)
            storage[entry.offset:entry.offset + entry.size] = x
            native.upload(arena, bytes(storage))
            before = native.report()
            start = perf_counter_ns()
            native.execute(schedules[mode])
            elapsed = perf_counter_ns() - start
            after = native.report()
            counts = counter_delta(before, after)
            launches = len(graph.launches)
            require(counts["launch_attempts"] == counts["launches"] == launches
                    and counts["waits"] == (launches if mode == "fenced" else 1)
                    and not any(counts[key] for key in NO_ACTIVITY)
                    and not any(after[key] for key in ("pending_mask", "ambiguous_mask", "failed")),
                    "Flash15 resident completion and transfer counts")
            read = readback(graph, translate, native.download(arena))
            require(read(graph.input) == x, "Flash15 model input changed")
            result, checks = check_device(graph, read, x)
            logits.append(result)
            runs.append(dict(mode=mode, input=variant, elapsed_ns=elapsed, counters=counts,
                             logits_sha256=digest(result), checks=checks))
    finally:
        if native.session:
            require(native.close() == 0 and not native.session, "Flash15 owner retained")
    require(logits[0] == logits[1] == logits[2] == logits[3], "Flash15 ABBA logits differ")
    validate_causality(logits[0], logits[4], logits[5])
    for index, blob in enumerate(logits):
        (args.out / f"logits-{index}.f32").write_bytes(blob)
    return dict(event="flash15_pass", pd=args.pd, model="two-block-causal-transformer", launches=launches,
                arena_bytes=arena.size, input_controls=dict(early_reaches_last=True, no_future_leak=True),
                abba_bitwise=True, images=IMAGE_SHA256, runs=runs,
                median_ns={mode: median(row["elapsed_ns"] for row in runs if row["input"] == "base" and row["mode"] == mode)
                           for mode in ("fenced", "continuous")})


def main():
    cli = ArgumentParser(description=__doc__)
    for key in ("native", "grants", "images", "out"):
        cli.add_argument("--" + key, type=Path, required=(key != "out"),
                         default=Path("flash15") if key == "out" else None)
    cli.add_argument("--native-sha256", required=True)
    cli.add_argument("--pd", type=int, choices=(0, 1), default=0)
    args = cli.parse_args()
    report = json.dumps(run(args), indent=2)
    (args.out / "report.json").write_text(report + "\n", encoding="ascii")
    print(json.dumps(json.loads(report)), flush=True)


if __name__ == "__main__":
    main()
