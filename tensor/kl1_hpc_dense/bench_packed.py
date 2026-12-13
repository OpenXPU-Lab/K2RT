# SPDX-License-Identifier: Apache-2.0
"""Compare complete resident M28 against seven optimized T4 projections."""

from argparse import ArgumentParser
import json
from pathlib import Path
from time import perf_counter_ns
from zipfile import ZipFile

from compiler.v04.commands import View, Wait
from compiler.v04.packed_graph import GUARD
from examples.kl1_v04.harness import parse_grants
from runtime.native import Native, counter_delta
from tensor.kl1_hpc_exact import quad

from . import pack28
from .bench import schedule
from .contract import FINISH, PRODUCT, geometry
from .run import KEYS, check, digest, setup


def layout(pd, shape, values):
    m, n, groups, pitch = shape
    rows, slices, _ = geometry(m, groups)
    check(m == pack28.TOKENS, "dense packed M28")
    main, blob, guards, views, dense = setup(pd, shape, values, "full")
    work = bytearray()

    def append(raw):
        guards.append(View(pd, 1, len(work), len(GUARD)))
        work.extend(GUARD)
        view = View(pd, 1, len(work), len(raw))
        work.extend(raw)
        return view

    source = append(values["x"])
    x4, a4, meta4 = quad.pack_spans((4, groups))
    pack_checks = {"dense": [(views["a"], values["a"]), (views["meta"], values["meta"])], "four": []}
    operands = []
    for block, first in enumerate(range(0, m, 4)):
        x = View(pd, 1, source.offset + block * x4, x4)
        activation, metadata = append(b"\xa5" * a4), append(b"\xa5" * meta4)
        wanted = bytearray()
        for group in range(groups):
            start = (group * rows + first * 4) * 32
            wanted.extend(values["a"][start:start + 512])
        wanted.extend(bytes(512))
        mdstart = first * slices * 64
        pack_checks["four"].extend(((activation, bytes(wanted)), (metadata, values["meta"][mdstart:mdstart+meta4])))
        output = View(pd, 0, views["expected"].offset + first * pitch * 4, (3 * pitch + n) * 4)
        operands.append((x, activation, metadata, views["w"], views["s"], output))
    guards.append(View(pd, 1, len(work), len(GUARD)))
    work.extend(GUARD)
    other = View(pd, 1, 0, len(work))
    check(main.size + other.size < 128 << 20, "dense packed allocation budget")
    sizes = {(pd, 0): main.size, (pd, 1): other.size}
    packed = pack28.lower(pd, source, views["a"], views["meta"], groups, sizes)
    four = [command for args in operands for command in quad.lower_multi(pd, *args, (4, n, groups, pitch), sizes)]
    graphs = dict(four=(*four, Wait(pd)), dense=(packed, *dense))
    return ((main, blob), (other, bytes(work))), guards, dict(views, x=source), pack_checks, graphs


def record_array(archive, name, raw, dtype):
    # The retained NPZ requires only the Python standard library on the owner.
    width = int(dtype[-1])
    check(len(raw) % width == 0, "packed capture type extent")
    header = repr(dict(descr=dtype, fortran_order=False, shape=(len(raw) // width,))).encode("ascii")
    header += b" " * (-(11 + len(header)) % 64) + b"\n"
    archive.writestr(name + ".npy", b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header + raw)


def run(args):
    check(digest(args.native.read_bytes()) == args.native_sha256, "dense packed native identity")
    grants, grant_sha = parse_grants(args.grants, {args.pd})
    spec = json.loads((args.data / "case.json").read_bytes())
    shape = tuple(spec["shape"])
    values = {key: (args.data / f"{key}.bin").read_bytes() for key in (*KEYS, "x")}
    check(all(digest(raw) == spec["sha256"][key] for key, raw in values.items()), "dense packed fixture identity")
    admission = json.loads(args.pack_proof.read_bytes())
    target = [case for case in admission["cases"] if case["groups"] == shape[2] and case["input"] == digest(values["x"])]
    check(len(target) == 1 and target[0]["outputs"] == [digest(values["a"]), digest(values["meta"])], "M28 pack proof fixture")
    images = quad.catalog(args.t4_images)
    product_proof = json.loads(args.proof.read_bytes())
    check(list(shape) in [case["shape"] for case in product_proof["cases"]], "M28 product proof shape")
    for name, kernel in (("product", PRODUCT), ("finish", FINISH)):
        image = (args.images / f"{name}.bin").read_bytes()
        identity = product_proof["images"][name]["bin"]
        check(digest(image) == identity, "M28 product linked image identity")
        images[kernel.symbol] = dict(pc=0, sha256=identity), image
    identity = admission["images"]["bin"]
    image = (args.pack_proof.parent / "pack.bin").read_bytes()
    check(digest(image) == identity, "M28 pack linked image identity")
    images[pack28.PACK.symbol] = dict(pc=0, sha256=identity), image
    arenas, guards, views, expected, graphs = layout(args.pd, shape, values)
    output = views["expected"]
    args.out.mkdir(parents=True)
    native = Native(args.native, replay=True, mixed=True, sdnn=True)
    runs = []
    try:
        native.open(grants)
        for view, raw in arenas:
            native.allocate(args.pd, view.allocation, view.size)
            native.upload(view, raw)
        for kernel in dict.fromkeys(op.kernel for graph in graphs.values() for op in graph[:-1]):
            descriptor, payload = images[kernel.symbol]
            engine = "cl" if "kl1.cl4.core16" in kernel.capabilities else "sdnn"
            native.bind(args.pd, kernel, descriptor, payload, engine=engine)
        for graph in graphs.values():
            native.prevalidate(graph)
        for index, (phase, pair, arm) in enumerate(schedule(args.pairs, args.reverse)):
            graph = graphs[arm]
            native.upload(output, b"\xa5" * output.size)
            if phase == "verify":
                for view, _ in expected[arm]:
                    native.upload(view, b"\xa5" * view.size)
                if arm == "dense":
                    native.upload(views["partial"], b"\xa5" * views["partial"].size)
            before = native.report()
            start = perf_counter_ns()
            native.execute(graph)
            stop = perf_counter_ns()
            after = native.report()
            counts = counter_delta(before, after)
            check(stop > start and counts["launch_attempts"] == counts["launches"] == len(graph)-1
                  and counts["waits"] == 1 and not any(counts[key] for key in (
                      "h2d_bytes", "d2h_bytes", "copy_bytes", "code_h2d_bytes", "code_d2h_bytes",
                      "allocations", "releases", "bindings"))
                  and not any(after[key] for key in ("failed", "pending_mask", "ambiguous_mask")), "packed graph retirement")
            observed = native.download(output)
            (args.out / f"run-{index:03}.f32").write_bytes(observed)
            record = dict(phase=phase, pair=pair, arm=arm, start_ns=start, stop_ns=stop, elapsed_ns=stop-start,
                          counters=counts, output_sha256=digest(observed), bitwise=observed == values["expected"])
            if phase == "verify":
                readbacks = []
                targets = expected[arm] + ([(views["partial"], values["partial"])] if arm == "dense" else [])
                with ZipFile(args.out / f"run-{index:03}-aux.npz", "w") as archive:
                    for part, (view, wanted) in enumerate(targets):
                        raw = native.download(view)
                        dtype = "<f4" if view == views["partial"] else "|i1" if part % 2 == 0 else "<i4"
                        member = f"buffer_{part:02}"
                        record_array(archive, member, raw, dtype)
                        readbacks.append(dict(member=member, sha256=digest(raw), expected=digest(wanted),
                                              size=view.size, exact=raw == wanted))
                record["readbacks"] = readbacks
            (args.out / f"run-{index:03}.json").write_text(json.dumps(record), encoding="ascii")
            runs.append(record)
            check(record["bitwise"] and all(item["exact"] for item in record.get("readbacks", ())), "packed intermediates or output differ")
            check(all(native.download(guard) == GUARD for guard in guards), "packed comparison canary changed")
        check(all(native.download(views[key]) == values[key] for key in ("x", "w", "s")), "packed comparison input changed")
    finally:
        if native.session:
            check(native.close() == 0 and not native.session, "live packed comparison owner after close")
    report = dict(schema="k2rt.hpc.dense.packed.v1", shape=shape, fixture=spec, pd=args.pd,
                  images={name: value[0]["sha256"] for name, value in images.items()}, native=args.native_sha256,
                  grant_sha256=grant_sha, proof_sha256=digest(args.proof.read_bytes()), pairs=args.pairs,
                  pack_proof_sha256=digest(args.pack_proof.read_bytes()), reverse=args.reverse, runs=runs,
                  timing="resident FP32 activation and Q8_0 weights through packing, products, finish and one trailing wait")
    (args.out / "report.json").write_text(json.dumps(report, allow_nan=False), encoding="ascii")
    print(json.dumps(dict(event="hpc_dense_packed_pass", pd=args.pd, shape=shape, runs=len(runs))), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("native", "grants", "images", "t4-images", "data", "proof", "pack-proof", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--native-sha256", required=True)
    cli.add_argument("--pd", type=int, choices=(0, 1), required=True)
    cli.add_argument("--pairs", type=int, default=0)
    cli.add_argument("--reverse", action="store_true")
    run(cli.parse_args())
