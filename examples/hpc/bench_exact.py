# SPDX-License-Identifier: Apache-2.0
"""CL-only or paired CL/SDNN timing with identical operands and fenced results."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns
import json

from compiler.v04 import stream16
from compiler.v04.commands import Launch, View, Wait, check_launch
from compiler.v04.packed_graph import GUARD
from examples.kl1_v04.harness import parse_grants
from runtime.native import Native, counter_delta
from tensor.kl1_hpc_exact import contract, single, quad as exact_quad
from tensor.kl1_hpc_four import contract as quad
from .bench_four import check, digest, schedule

EXACT = "f83abea1ad194fc010f0b7c1ecc2c29a7252c67e9fbf9c64ed078c16c6b0ed97"
STREAM = {"pack": "ab449b62ad617ba55774ae3ca2431c134b2b0fd7a3488b0371cdeb3c9ba661ce",
          "product": "f5f3bf1adbc71b5a6c0b8dab7ab6346f9641708f7520e7a23046058259ab7eb1"}


def checked(path, pin):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == pin, "file identity " + path.name)
    return raw


def timed(native, graph):
    before = native.report()
    start = perf_counter_ns()
    native.execute(graph)
    stop = perf_counter_ns()
    after = native.report()
    d = counter_delta(before, after)
    check(start < stop and d["waits"] == 1 and d["launches"] == d["launch_attempts"] == len(graph) - 1,
          "wrong command count")
    check(not any(d[k] for k in ("h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes", "code_d2h_bytes",
                                 "allocations", "releases", "bindings"))
          and not any(after[k] for k in ("failed", "pending_mask", "ambiguous_mask")), "unexpected transfer or state")
    return dict(start_ns=start, stop_ns=stop, elapsed_ns=stop - start, counters=d)


def joint_configuration(spec, *, single_schedule=False):
    """Admit calibrated pack/product tuples only, before any owner is opened."""
    m, g, shift = spec["scalars"]
    contract.pack_spans((m, g, shift))
    item = spec["product"]
    n, pitch = item["n"], item["pitch"]
    shape = item["shape"]
    check(not single_schedule, "single-worker experiments are pack-only")
    check(type(n) is int and type(pitch) is int and isinstance(shape, (tuple, list))
          and all(type(v) is int for v in shape) and tuple(shape) == (m, n, g, pitch),
          "inconsistent M, N, K/32 or pitch")
    adapter = single if m == 1 else exact_quad
    check(shift == adapter.PACK_LOG2.get(g), "unreviewed joint worker partition")
    check(m != 1 or pitch == n, "Stream16 requires contiguous output")
    scalars = (n, g, 16, 0) if m == 1 else (m, n, g, pitch)
    check(scalars in adapter.SHAPES, "unreviewed joint shape")
    return scalars, adapter.product_spans(scalars)


def run(args):
    checked(args.native, args.native_sha256)
    grants, grant_hash = parse_grants(args.grants, {args.pd})
    spec = json.loads(checked(args.data / "spec.json", args.spec_sha256))
    m, g, shift = spec["scalars"]
    sizes = contract.pack_spans((m, g, shift))
    original = stream16 if m == 1 else quad
    old = (g,) if m == 1 else (m, g)
    check(sizes == original.pack_spans(old), "different physical ABI")
    check(not args.single or shift, "need a second schedule to compare")
    x = checked(args.data / "x.bin", spec["x_sha256"])
    expected = contract.packed_reference(x, m, g)
    check(list(map(digest, expected)) == spec["pack_sha256"], "host integer oracle")
    pins = STREAM if m == 1 else quad.IMAGE_PINS
    control = checked(args.images / "old.bin", pins["pack"])
    new = checked(args.images / "new.bin", EXACT)
    operands = [x, *(b"\xa5" * size for size in sizes[1:])]
    joint = "product" in spec
    if joint:
        item = spec["product"]
        product_args, (a, w, s, meta, y) = joint_configuration(spec, single_schedule=args.single)
        check((a, meta) == sizes[1:], "product packing mismatch")
        image = checked(args.images / "product.bin", pins["product"])
        values = [checked(args.data / (key + ".bin"), item["sha256"][key]) for key in ("w", "s", "y")]
        check([len(b) for b in values] == [w, s, y], "unexpected matrix extents")
        operands.extend((values[0], values[1], b"\xa5" * y))
        expected = (*expected, values[2])
    external = tuple(View(args.pd, j, 0, len(blob) + 2 * len(GUARD)) for j, blob in enumerate(operands))
    inner = tuple(View(args.pd, j, len(GUARD), len(blob)) for j, blob in enumerate(operands))
    check(sum(v.size for v in external) < 128 << 20, "component size")
    written = (1, 2, 5) if joint else (1, 2)
    pd = args.pd
    arms = ("single" if args.single else "integer", "parallel" if shift else "native")
    images = {contract.PACK.symbol: EXACT}
    args.out.mkdir(parents=True)
    runs = []
    native = Native(args.native, replay=True, mixed=joint, sdnn=joint)
    try:
        native.open(grants)
        for v, raw in zip(external, operands, strict=True):
            native.allocate(pd, v.allocation, v.size)
            native.upload(v, GUARD + raw + GUARD)
        native.bind(pd, contract.PACK, {"pc": 0, "sha256": EXACT}, new, engine="cl")
        if args.single:
            base = contract.lower(pd, *inner[:3], (m, g, 0), native.extents)
        else:
            images[original.PACK.symbol] = digest(control)
            native.bind(pd, original.PACK, {"pc": 0, "sha256": digest(control)}, control, engine="cl")
            base = Launch(pd, original.PACK, (*inner[:3], *old))
            check_launch(base, original.PACK, native.extents)
        candidate = contract.lower(pd, *inner[:3], (m, g, shift), native.extents)
        tail = (Wait(pd),)
        if joint:
            images[original.PRODUCT.symbol] = digest(image)
            native.bind(pd, original.PRODUCT, {"pc": 0, "sha256": digest(image)}, image, engine="sdnn")
            compute = Launch(pd, original.PRODUCT, (*(inner[i] for i in (1, 3, 4, 2, 5)), *product_args))
            check_launch(compute, original.PRODUCT, native.extents)
            tail = (compute, *tail)
        graphs = {"two": (base, *tail), "four": (candidate, *tail)}
        for graph in graphs.values():
            native.prevalidate(graph)
        for index, (phase, pair, key) in enumerate(schedule(args.pairs, args.reverse)):
            for i in written:
                native.upload(inner[i], operands[i])
            sample = timed(native, graphs[key])
            output_hashes = []
            for i, ref in zip(written, expected, strict=True):
                actual = native.download(external[i])
                (args.out / f"{index:03}-{i}.bin").write_bytes(actual)
                check(actual[:len(GUARD)] == actual[-len(GUARD):] == GUARD, "output canary")
                body = actual[len(GUARD):-len(GUARD)]
                check(body == ref, f"mismatch at trial {index} buffer {i}")
                output_hashes.append(digest(body))
            runs.append(dict(run=index, pair=pair, phase=phase, arm=arms[int(key == "four")],
                             output_sha256=output_hashes, bitwise=True, **sample))
        for i, raw in enumerate(operands):
            if i not in written:
                check(native.download(external[i]) == GUARD + raw + GUARD, "input or guard changed")
    finally:
        if native.session:
            check(native.close() == 0 and not native.session, "owner close")
    report = dict(schema="k2rt.hpc.exact.v1", pd=pd, arms=arms, spec=spec, images=images, runs=runs,
                  pairs=args.pairs, reverse=args.reverse, activation_bytes=list(sizes), grant=grant_hash,
                  native=args.native_sha256, guards=2 * len(operands), guard_bytes=len(GUARD),
                  mode="pack+product+wait" if joint else "pack+wait",
                  scope="calibrated-joint" if joint else "pack-only-research")
    (args.out / "report.json").write_text(json.dumps(report, allow_nan=False), encoding="ascii")
    print(json.dumps(dict(event="hpc_exact_pass", pd=pd, arms=arms, trials=len(runs))), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for item in ("native", "grants", "images", "data", "out"):
        cli.add_argument("--" + item, type=Path, required=True)
    for item in ("native-sha256", "spec-sha256"):
        cli.add_argument("--" + item, required=True)
    cli.add_argument("--pd", type=int, choices=(0, 1), required=True)
    cli.add_argument("--pairs", type=int, default=0)
    cli.add_argument("--reverse", action="store_true")
    cli.add_argument("--single", action="store_true", help="Use one worker per K1024 for the pack-only control")
    run(cli.parse_args())
