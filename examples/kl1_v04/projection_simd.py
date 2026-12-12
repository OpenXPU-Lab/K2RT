"""Resident real-weight single-projection A/B under an external K200 window."""
import argparse
from hashlib import sha256
import json
from os import fstat
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from compiler.v04.commands import BUFFER, U32, Kernel, Operation, Signature, View, lower
from tensor.kl1_projection_simd.reference import operands, ordered, panel_weights, panel_x
from tools.kl1.extract_image import image

from . import archives as a, workers
from .native import Native, counter_delta


GUARD = bytes((i * 41 + 107) & 255 for i in range(64))


def log(event, **fields):
    print(json.dumps(dict(event=event, **fields), sort_keys=True), flush=True)


def prepare(args):
    review = json.loads(a.checked(args.candidate / "review.json", args.review_sha))
    a.require(review["schema"] == "k2rt-v04-kl1-q8-simd-review/v1" and
              review["device_execution"] is False and (review["clusters"], review["cores"]) == (4, 16), "review ABI")
    phase = "prefill_packed" if args.phase == "prefill" and args.layout == "packed" else args.phase
    tokens = 1 if phase == "decode" else 28
    width = a.HIDDEN
    selected = review["kernels"][phase]
    a.require(selected["symbol"] == "k2rt_v04_q8_simd_" + phase and selected["pc"] == 0 and selected["words"] == 9
              and 0 < selected["stack_frame_bytes"] < 16256, "unexpected target entry")
    originals = []
    for build in ("final-a", "final-b"):
        payload = a.checked(args.candidate / build / (phase + ".bin"), selected["sha256"]["bin"])
        elf = a.checked(args.candidate / build / (phase + ".elf"), selected["sha256"]["elf"])
        a.require(image(elf) == payload and len(payload) == selected["payload_bytes"], "candidate payload/ELF binding")
        originals.append(payload)
    a.require(originals[0] == originals[1], "candidate rebuild")
    spec = dict(sha256=selected["sha256"]["bin"], pc=0)
    raw = next(kernel for kernel in workers.KERNELS if kernel.symbol.endswith(
        "gemv_q8_full" if tokens == 1 else "gemm_q8_full"))
    raw_image = workers.load_images(args.assets)[raw.symbol]
    oracle = a.load_reference(args.reference)
    with args.weights.open("rb") as f:
        stamp = fstat(f.fileno())
        a.require(a.file_hash(f) == a.WEIGHTS, "real GGUF identity mismatch")
        fixture = workers.fixture_plan(args.pd, args.phase, GUARD, a.compile_operations)
        uploads, oracle64 = workers.fixture_data(args.assets, f, args.phase, oracle, fixture)
        after = fstat(f.fileno())
        a.require((stamp.st_size, stamp.st_ctime_ns, stamp.st_mtime_ns) ==
                  (after.st_size, after.st_ctime_ns, after.st_mtime_ns), "GGUF changed while reading fixture")
    w, x_raw, poison = (blob for _, blob in uploads)
    blocks, scales, x = operands(w, x_raw, width, width, tokens)
    expected = ordered(blocks, scales, x)
    computed = np.frombuffer(expected, dtype="<f4").reshape(oracle64.shape).astype(np.float64)
    rel = float(np.linalg.norm(computed - oracle64) / np.linalg.norm(oracle64))
    a.require(np.isfinite(rel) and rel < .001, "ordered FP32 and FP64 references diverged")
    start = perf_counter_ns()
    wt = panel_weights(w, width, width)
    x_panel = panel_x(x) if phase == "prefill_packed" else x_raw
    pack_ns = perf_counter_ns() - start

    layouts = ("group32-tile128-q8_0", "k-major-padded-f32" if phase == "prefill_packed" else "row-major",
               "row-major")
    signature = Signature("project_simd", ("q8_0", "f32", "f32"), layouts)

    def spans(values):
        a.require(tuple(values) == (width, width, tokens), "component geometry outside admitted plan")
        return len(wt), len(x_panel), len(expected)

    candidate = Kernel(signature, selected["symbol"], (BUFFER, BUFFER, BUFFER, U32, U32, U32),
                       4, 16, a.FEATURES, spans)
    cursor = 0
    guards = []
    data = []
    blobs = (w, wt, x_raw, x_panel, poison, poison)
    for blob in blobs:
        guards.append(View(args.pd, 0, cursor, len(GUARD)))
        cursor += len(GUARD)
        a.require(len(blob) % 64 == 0, "unaligned component extent")
        data.append(View(args.pd, 0, cursor, len(blob)))
        cursor += len(blob)
        guards.append(View(args.pd, 0, cursor, len(GUARD)))
        cursor += len(GUARD)
    caps = {(args.pd, 0): cursor}
    calls = [[Operation(args.pd, raw.signature, (data[0], data[2], data[4], width, width, tokens))],
             [Operation(args.pd, candidate.signature, (data[1], data[3], data[5], width, width, tokens))]]
    plans = [lower(call, (raw, candidate), caps, {args.pd: a.FEATURES}) for call in calls]
    log("prepared", phase=phase, shape=[width, width, tokens], candidate=spec["sha256"], raw=raw_image[0]["sha256"],
        weight_bytes=len(w), raw_activation_bytes=len(x_raw), candidate_activation_bytes=len(x_panel),
        weights_sha=sha256(w).hexdigest(), activation_sha=sha256(x_raw).hexdigest(),
        output_sha=sha256(expected).hexdigest(), rel_l2_fp64=rel, host_panel_pack_ns=pack_ns,
        launch_geometry=[4, 16], arena_bytes=cursor)
    return (raw, candidate), (raw_image, (spec, originals[0])), plans, guards, tuple(zip(data, blobs, strict=True)), caps, expected


def bench(args, fixture):
    a.require(0 < args.pairs <= 20, "invalid pair count")
    kernels, images, plans, guards, data, capacities, expected = fixture
    grants = [grant for grant in json.loads(args.grant.read_bytes()) if grant["pd"] == args.pd]
    a.require(len(grants) == 1, "one admitted device grant required")
    with args.provider.open("rb") as lib:
        a.require(a.file_hash(lib) == args.provider_sha, "provider identity mismatch")
    native = Native(args.provider)
    try:
        native.open(grants)
        native.allocate(args.pd, 0, capacities[args.pd, 0])
        for kernel, item in zip(kernels, images, strict=True):
            native.bind(args.pd, kernel, *item)
        for commands in plans:
            native.prevalidate(commands)
        for view, blob in data:
            native.upload(view, blob)
        for view in guards:
            native.upload(view, GUARD)
        start_report = native.report()
        for i, commands in enumerate(plans):
            native.execute(commands)
            actual = native.download(data[-2 + i][0])
            different = int(np.count_nonzero(np.frombuffer(actual, dtype="<u4") != np.frombuffer(expected, dtype="<u4")))
            log("numerics", variant=i, different_f32_words=different, output_sha=sha256(actual).hexdigest())
            a.require(different == 0, "device output differs from ordered host FP32")
        a.require(all(native.download(view) == GUARD for view in guards), "initial guard mismatch")
        check_report = native.report()
        a.require(counter_delta(start_report, check_report)["launches"] == 2, "initial device task mismatch")

        first = native.report()
        for index in range(args.pairs):
            for order in ((0, 1), (1, 0)):
                elapsed = [0, 0]
                for i in order:
                    start = perf_counter_ns()
                    native.execute(plans[i])
                    elapsed[i] = perf_counter_ns() - start
                log("pair", index=index, order="AB" if order[0] == 0 else "BA", raw_ns=elapsed[0],
                    candidate_ns=elapsed[1], weight_payload_bytes=len(data[0][1]), timing="resident_launch_wait")
        delta = counter_delta(first, native.report())
        a.require(delta["launches"] == delta["launch_attempts"] == delta["waits"] == 4 * args.pairs and
                  delta["h2d_bytes"] == delta["d2h_bytes"] == delta["allocations"] == 0, "resident counter mismatch")
        a.require(all(native.download(view) == blob for view, blob in data[:-2]), "device modified input")
        a.require(all(native.download(view) == expected for view, _ in data[-2:]), "repeat output drift")
        a.require(all(native.download(view) == GUARD for view in guards), "post-run guard mismatch")
        log("passed", timed_counters=delta, expected_driver_launches=4 * args.pairs + 2, provider=native.report())
    finally:
        if native.session:
            code = native.close()
            log("close", status=code, provider=native.report() if native.session else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("decode", "prefill"), required=True)
    parser.add_argument("--layout", choices=("packed", "row"), default="packed")
    parser.add_argument("--pd", type=int, choices=(0, 1), default=0)
    parser.add_argument("--pairs", type=int, default=5)
    for name in ("assets", "weights", "reference", "candidate", "provider", "grant"):
        parser.add_argument("--" + name, type=Path, required=name not in ("provider", "grant"))
    parser.add_argument("--review-sha", required=True)
    parser.add_argument("--provider-sha")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not args.preflight and not (args.provider and args.provider_sha and args.grant):
        parser.error("device testing requires --provider, --provider-sha, and --grant")
    fixture = prepare(args)
    if not args.preflight:
        bench(args, fixture)


if __name__ == "__main__":
    main()
