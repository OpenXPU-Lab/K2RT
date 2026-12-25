# SPDX-License-Identifier: Apache-2.0
"""Read back every sentinel of the bounded EW rounding diagnostic."""

from argparse import ArgumentParser
import json
from pathlib import Path

from compiler.v04.commands import View, Wait
from compiler.v04.packed_graph import GUARD
from examples.kl1_v04.harness import parse_grants
from runtime.native import Native, counter_delta

from .ew_fma import PROBE, ROWS, digest, fixture, lower, references
from .run import check


def run(args):
    check(digest(args.native.read_bytes()) == args.native_sha256, "EW rounding provider identity")
    grants, grant_sha = parse_grants(args.grants, {args.pd})
    source, scales = fixture(args.rows)
    theory = references(source, scales, args.rows)
    dist = sum(theory["separate"][i:i+4] != theory["fused"][i:i+4] for i in range(0, len(theory["fused"]), 4))
    certificate = json.loads(args.proof.read_bytes())
    check([c["direct"] for c in certificate["cases"] if c["rows"] == args.rows and c["sentinels"] == dist and
           c["source"] == digest(source) and c["scales"] == digest(scales) and c["theory"] ==
           {k: digest(v) for k, v in theory.items()}] == [0, 1], "EW rounding fixture proof identity")
    image = args.image.read_bytes()
    check(digest(image) == certificate["images"]["bin"], "EW rounding image identity")
    arena, views = bytearray(GUARD), []
    for raw in (source, scales, b"\xa5" * len(scales)):
        views.append(View(args.pd, 0, len(arena), len(raw)))
        arena.extend(raw)
        arena.extend(GUARD)
    memory = View(args.pd, 0, 0, len(arena))
    output = views[-1]
    graph = {mode: (lower(args.pd, *views, args.rows, mode, {(args.pd, 0): memory.size}), Wait(args.pd))
             for mode in (0, 1)}
    args.out.mkdir(parents=True)
    native = Native(args.native, replay=True, sdnn=True)
    runs = []
    try:
        native.open(grants)
        native.allocate(args.pd, 0, memory.size)
        native.upload(memory, bytes(arena))
        native.bind(args.pd, PROBE, dict(pc=0, sha256=digest(image)), image, engine="sdnn")
        for mode in (0, 1):
            native.prevalidate(graph[mode])
            native.upload(output, b"\xa5" * output.size)
            before = native.report()
            native.execute(graph[mode])
            after = native.report()
            counters = counter_delta(before, after)
            entire = native.download(memory)
            lo, hi = output.offset, output.offset + output.size
            observed = entire[lo:hi]
            (args.out / f"mode-{mode}.f32").write_bytes(observed)
            diffs = {name: sum(observed[i:i+4] != raw[i:i+4] for i in range(0, output.size, 4)) for name, raw in theory.items()}
            runs.append(dict(mode=mode, sha256=digest(observed), mismatched_words=diffs, counters=counters))
            check(entire[:lo] == arena[:lo] and entire[hi:] == arena[hi:] and
                  counters["launch_attempts"] == counters["launches"] == counters["waits"] == 1
                  and not any(counters[key] for key in ("h2d_bytes", "d2h_bytes", "copy_bytes"))
                  and not any(after[key] for key in ("failed", "pending_mask", "ambiguous_mask")),
                  "EW rounding guards or retirement")
            if mode == 0:
                check(observed == theory["separate"], "EW rounding two-step baseline differs")
    finally:
        if native.session:
            check(native.close() == 0 and not native.session, "EW rounding live owner after close")
    matching = [name for name, diffs in runs[-1]["mismatched_words"].items() if not diffs]
    report = dict(schema="k2rt.hpc.dense.ew-fma.run.v1", pd=args.pd, rows=args.rows, native=args.native_sha256,
                  image=digest(image), grant_sha256=grant_sha, proof_sha256=digest(args.proof.read_bytes()),
                  distinct_sentinels=dist, theory={k: digest(v) for k, v in theory.items()}, runs=runs, matching=matching)
    (args.out / "report.json").write_text(json.dumps(report), encoding="ascii")
    print(json.dumps(dict(event="hpc_dense_ew_fma_pass", pd=args.pd, rows=args.rows, matching=matching)), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("native", "grants", "image", "proof", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--native-sha256", required=True)
    cli.add_argument("--pd", type=int, choices=(0, 1), required=True)
    cli.add_argument("--rows", type=int, choices=ROWS, required=True)
    run(cli.parse_args())
