# SPDX-License-Identifier: Apache-2.0
"""Run one admitted EW control and coefficient probe with complete readback."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter_ns

from compiler.v04.commands import View, Wait
from compiler.v04.packed_graph import GUARD
from examples.kl1_v04.harness import parse_grants
from runtime.native import Native, counter_delta

from .ew_wide import IMAGE_PIN, PROBE, catalog, digest, fixture, lower, reference, require


def run(args):
    require(digest(args.native.read_bytes()) == args.native_sha256, "EW probe provider identity")
    grants, grant_hash = parse_grants(args.grants, {args.pd})
    descriptor, image = catalog(args.images)[PROBE.symbol]
    input_data, scale_data = fixture(args.rows)
    signatures = reference(input_data, scale_data, args.rows)
    args.out.mkdir(parents=True)

    arena = bytearray(GUARD)
    views = []
    for data in (input_data, scale_data, b"\xa5" * len(input_data)):
        views.append(View(args.pd, 0, len(arena), len(data)))
        arena.extend(data)
        arena.extend(GUARD)
    storage = View(args.pd, 0, 0, len(arena))
    x, scales, output = views
    capacities = {(args.pd, 0): storage.size}
    modes = (0,) if args.control_only else (0, 1)
    commands = {mode: (lower(args.pd, x, scales, output, (args.rows, mode), capacities), Wait(args.pd))
                for mode in modes}

    native = Native(args.native, replay=True, mixed=True, sdnn=True)
    runs = []
    try:
        native.open(grants)
        native.allocate(args.pd, 0, storage.size)
        native.upload(storage, bytes(arena))
        native.bind(args.pd, PROBE, descriptor, image, engine="sdnn")
        for mode in modes:
            native.prevalidate(commands[mode])
            native.upload(output, b"\xa5" * output.size)
            before = native.report()
            start = perf_counter_ns()
            native.execute(commands[mode])
            stop = perf_counter_ns()
            after = native.report()
            counts = counter_delta(before, after)
            actual = native.download(storage)
            out_start, out_end = output.offset, output.offset + output.size
            result = actual[out_start:out_end]
            (args.out / f"mode-{mode}.f32").write_bytes(result)
            intact = actual[:out_start] == arena[:out_start] and actual[out_end:] == arena[out_end:]
            matched = [name for name, expected in signatures.items() if result == expected]
            record = dict(mode=mode, start_ns=start, stop_ns=stop, elapsed_ns=stop-start, counters=counts,
                          output_sha256=digest(result), matched=matched, guards_and_inputs_intact=intact)
            (args.out / f"mode-{mode}.json").write_text(json.dumps(record), encoding="ascii")
            runs.append(record)
            require(intact, "EW probe input or guard changed")
            require(stop > start and counts["launch_attempts"] == counts["launches"] == counts["waits"] == 1
                    and not any(counts[key] for key in ("h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes",
                                                        "code_d2h_bytes", "allocations", "releases", "bindings"))
                    and not any(after[key] for key in ("failed", "pending_mask", "ambiguous_mask")),
                    "EW probe launch and retirement counters")
            if mode == 0:
                require("broadcast" in matched, "EW probe expanded-scale control mismatch")
    finally:
        if native.session:
            require(native.close() == 0 and not native.session, "EW probe live provider after close")

    summary = dict(pd=args.pd, rows=args.rows, native_sha256=args.native_sha256, grant_sha256=grant_hash,
                   image_sha256=IMAGE_PIN, input_sha256=digest(input_data), scale_sha256=digest(scale_data),
                   references={name: digest(expected) for name, expected in signatures.items()}, runs=runs)
    (args.out / "report.json").write_text(json.dumps(summary), encoding="ascii")
    print(json.dumps(dict(event="hpc_dense_ew_wide_pass", pd=args.pd, rows=args.rows, modes=modes,
                          coefficient_matches=runs[-1]["matched"] if 1 in modes else None)), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("native", "grants", "images", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--native-sha256", required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), required=True)
    parser.add_argument("--rows", type=int, choices=(32, 64, 128), required=True)
    parser.add_argument("--control-only", action="store_true")
    run(parser.parse_args())
