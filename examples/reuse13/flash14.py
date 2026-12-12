# SPDX-License-Identifier: Apache-2.0
"""Compile and compare the original community F16 FlashAttention graph."""

from argparse import ArgumentParser
from hashlib import sha256, shake_256
import json
from math import exp, fsum, isfinite, sqrt
from pathlib import Path
from statistics import median
from struct import pack, unpack
from time import perf_counter_ns

from compiler.v04.commands import BUFFER, U32, Kernel, Launch, Signature, View, Wait, check_launch, overlaps
from examples.kl1_v04.harness import parse_grants
from runtime.native import Native, counter_delta


GUARD = bytes((i * 53 + 23) & 255 for i in range(256))
HEADS, QUERIES, WIDTH = 4, 4, 64
READBACK_MODE = "last_run_per_arm"
LICENSE_SHA256 = "5a6188205516b7179a3b8b869acaa22de1d6084f35b2cccade4225acd860966e"
IMAGE_SHA256 = {
    "range": "213a964b156346cb237a5823803d3775179e24badf43f9da5a48c3b391a8756c",
    "kq-reuse1024": "e479fc3f1ae3c07c6418a3807ba46a2191de8e3c07d6c0e6c7f1d312d7a964ab",
    "online-ordered": "ef58f531898508cba8857b41e0a895687337e3af746c4308365d6edc5c37f9e1",
    "pv-wide": "27ef3d64e7ebae74bc85eab0df83db19288f1d19c8ceefab2d7739ff0a83a088",
}
KERNELS = {
    "range": ("sdnn", "_Z18kunlun_flash_rangePfPKhPK21KunlunAttentionConfig", 3, 0),
    "kq-reuse1024": ("sdnn", "_Z25kunlun_flash_kq_reuse1024PfPKhS1_PKfS3_PK17KunlunFlashConfigii", 6, 2),
    "online-ordered": ("cl", "_Z27kunlun_flash_online_orderedPhPfS0_S0_PKfS2_PKhS2_PK17KunlunFlashConfigii", 9, 2),
    "pv-wide": ("sdnn", "_Z20kunlun_flash_pv_widePfPKhPKfS3_PK17KunlunFlashConfigii", 5, 2),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def spans(keys, block):
    require(type(keys) is int and type(block) is int and 32 <= block <= 512 and block % 32 == 0
            and block <= keys <= 8192 and keys % block == 0, "Flash14 physical block geometry")
    q = HEADS * QUERIES * WIDTH * 2
    kv = HEADS * keys * WIDTH * 2
    return dict(q=q, k=kv, v=kv, cfg=256, rcfg=256, mask=QUERIES * keys * 4, peak_k=32, peak_v=32,
                y=q * 2, score=HEADS * QUERIES * block * 4, acc=q * 2, partial=q * 2,
                stats=HEADS * QUERIES * 32, ranges=HEADS * 32)


def configurations(keys, block):
    """Serialize the pinned upstream config ABI for contiguous head-major F16 input."""
    spans(keys, block)
    heads, width, queries = HEADS, WIDTH, QUERIES

    def strides(length):
        step = width * 2
        return (2, step, length * step, heads * length * step)

    q_step, kv_step = strides(queries), strides(keys)
    y_step = (4, width * 4, heads * width * 4, queries * heads * width * 4)
    mask_step = (4, 4 * keys, 0, 0)
    cfg = pack("<37i2f", width, keys, queries, heads, heads, 1, 1, 1, block, queries,
               *q_step, *kv_step, *kv_step, *y_step, *mask_step, keys, queries, 1, 1,
               0, 1, 1, 1.0 / sqrt(width), 0.0).ljust(256, b"\0")
    rcfg = pack("<32i5f3i", width, queries, heads, 1, *q_step, *([0] * 16),
                1, 0, 0, 0, queries, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0).ljust(256, b"\0")
    return cfg, rcfg


def fixture(keys, block, prefix):
    geometry = spans(keys, block)
    require(len(prefix) == QUERIES and all(type(visible) is int and 0 <= visible <= keys for visible in prefix),
            "Flash14 fixture prefix")
    heads, width, queries = HEADS, WIDTH, QUERIES

    def input_tensor(label, count):
        raw = shake_256(label).digest(count)
        # Dyadic values are exact FP16, including the global maximum.
        numeric = [(code - 128) / 256.0 for code in raw]
        return pack(f"<{count}e", *numeric), numeric

    q, fq = input_tensor(b"flash14/q", queries * heads * width)
    k, fk = input_tensor(b"flash14/k", keys * heads * width)
    v, fv = input_tensor(b"flash14/v", keys * heads * width)
    config, range_config = configurations(keys, block)
    mask = pack(f"<{queries * keys}f", *(0.0 if pos < limit else float("-inf")
                                         for limit in prefix for pos in range(keys)))
    scratch = {name: bytes(geometry[name]) for name in ("y", "score", "acc", "partial", "stats", "ranges")}
    peak_k = pack("<8f", max(map(abs, fk)), *([0.0] * 7))
    peak_v = pack("<8f", max(map(abs, fv)), *([0.0] * 7))
    inputs = dict(q=q, k=k, v=v, cfg=config, rcfg=range_config, mask=mask, peak_k=peak_k, peak_v=peak_v)

    output = []
    for query, limit in enumerate(prefix):
        for head in range(heads):
            if limit == 0:
                output.extend([0.0] * width)
                continue
            q_start = (head * queries + query) * width
            k_start = head * keys * width
            q_row = fq[q_start:q_start + width]
            starts = range(k_start, k_start + limit * width, width)
            scores = [fsum(a * b for a, b in zip(q_row, fk[pos:pos + width], strict=True)) / sqrt(width)
                      for pos in starts]
            maximum = max(scores)
            weights = [exp(score - maximum) for score in scores]
            total = fsum(weights)
            output.extend(fsum(weight * fv[pos + col] for weight, pos in zip(weights, starts, strict=True)) / total
                          for col in range(width))
    q_peaks = b"".join(pack("<8f", max(map(abs, fq[head * queries * width:(head + 1) * queries * width])),
                            *([0.0] * 7)) for head in range(heads))
    return inputs, scratch, tuple(output), q_peaks


def compile_graph(pd, views, capacities, keys, block, *, fenced=False):
    """Lower resident buffers with known configuration bytes to same-owner commands."""
    geometry = spans(keys, block)
    require(set(views) == set(geometry) and all(views[name].size == size for name, size in geometry.items()),
            "Flash14 exact resident buffer spans")
    independent = tuple(views.values())
    require(not any(overlaps(left, right) for i, left in enumerate(independent) for right in independent[i + 1:]),
            "Flash14 distinct buffers overlap")
    bindings = {}
    commands = []

    def add(name, fields, scalars=()):
        engine, symbol, buffers, words = KERNELS[name]
        regions = tuple(views[field] for field in fields)
        spans = tuple(view.size for view in regions)
        def pointer_spans(arguments):
            if words and name == "online-ordered" and arguments == (keys, 0):
                return spans
            if words and (len(arguments) != 2 or arguments[1] != block or not 0 <= arguments[0] < keys
                          or arguments[0] % block):
                raise ValueError("Flash14 block command outside declared geometry")
            return spans

        key = bindings.get(name)
        if key is None:
            signature = Signature(name, tuple(fields), ("legacy-f16",))
            key = Kernel(signature, symbol, (BUFFER,) * buffers + (U32,) * words,
                         4, 8 if engine == "sdnn" else 16,
                         frozenset({"kl1.sdnn"} if engine == "sdnn" else {"kl1.cl4.core16"}),
                         pointer_spans)
            bindings[name] = key
        launch = Launch(pd, key, (*regions, *scalars))
        check_launch(launch, key, capacities)
        commands.append(launch)
        if fenced:
            commands.append(Wait(pd))

    add("range", ("ranges", "q", "rcfg"))
    online = ("y", "score", "acc", "stats", "partial", "score", "mask", "ranges", "cfg")
    for start in range(0, keys, block):
        add("kq-reuse1024", ("score", "k", "q", "peak_k", "ranges", "cfg"), (start, block))
        add("online-ordered", online, (start, block))
        add("pv-wide", ("partial", "v", "score", "peak_v", "cfg"), (start, block))
    add("online-ordered", online, (keys, 0))
    if not fenced:
        commands.append(Wait(pd))
    return bindings, tuple(commands)


def prepare_graphs(pd, inputs, scratch, keys, block, order, *, add_residual=False):
    require(bool(order) and set(order) <= {"fenced", "continuous"}, "Flash14 graph order")
    if add_residual:
        from . import flash14_residual

        inputs = dict(inputs, residual=flash14_residual.RESIDUAL)
        scratch = dict(scratch, **flash14_residual.SCRATCH)
    data = {(None, name): blob for name, blob in inputs.items()}
    for mode in dict.fromkeys(order):
        data.update({(mode, name): blob for name, blob in scratch.items()})
    views = {key: View(pd, index, len(GUARD), len(blob)) for index, (key, blob) in enumerate(data.items())}
    capacities = {(pd, view.allocation): view.size + 2 * len(GUARD) for view in views.values()}
    graphs, bindings = {}, {}
    for mode in dict.fromkeys(order):
        args = {name: view for (arm, name), view in views.items() if arm in (None, mode)}
        flash_views = {name: args[name] for name in spans(keys, block)}
        fenced = mode == "fenced"
        arm_bindings, graph = compile_graph(pd, flash_views, capacities, keys, block, fenced=fenced)
        if add_residual:
            graph = flash14_residual.append(pd, graph, args, capacities, fenced=fenced)
            arm_bindings["rows"] = flash14_residual.ROWS
        graphs[mode] = graph
        if not bindings:
            bindings = arm_bindings
        else:
            by_symbol = {kernel.symbol: bindings[name] for name, kernel in arm_bindings.items()}
            graphs[mode] = tuple(Launch(op.owner, by_symbol[op.kernel.symbol], op.arguments)
                                 if isinstance(op, Launch) else op for op in graphs[mode])
    return data, views, bindings, graphs


def compare_output(output, expected, prefix):
    actual = unpack(f"<{len(expected)}f", output)
    require(all(map(isfinite, actual)), "Flash14 output is non-finite")
    row_bytes = HEADS * WIDTH * 4
    for query, visible in enumerate(prefix):
        if visible == 0:
            start = query * row_bytes
            require(output[start:start + row_bytes] == bytes(row_bytes), "Flash14 fully masked row")
    errors = [value - reference for value, reference in zip(actual, expected, strict=True)]
    expected_energy = fsum(value * value for value in expected)
    relative = sqrt(fsum(error * error for error in errors) / expected_energy) if expected_energy else 0.0
    maximum = max(map(abs, errors))
    require(relative <= 0.003 and maximum <= 0.0006, "Flash14 FP64 accuracy gate")
    return dict(rel_l2=relative, max_abs=maximum, output_sha256=sha256(output).hexdigest())


def run(args):
    plan = json.loads(args.plan.read_bytes())
    keys, block, prefix = plan["keys"], plan["block"], tuple(plan["prefix"])
    inputs, scratch, expected, q_peaks = fixture(keys, block, prefix)
    require({name: sha256(blob).hexdigest() for name, blob in inputs.items()} == plan["inputs_sha256"],
            "Flash14 pinned input fixture")
    order = tuple(plan.get("order", ("fenced",)))
    add_residual = "residual_sha256" in plan
    pins = dict(IMAGE_SHA256)
    engines = {name: entry[0] for name, entry in KERNELS.items()}
    if add_residual:
        from . import flash14_residual

        pins["rows"] = flash14_residual.ROWS_IMAGE_SHA256
        engines["rows"] = "cl"
        require(plan["residual_sha256"] == sha256(flash14_residual.RESIDUAL).hexdigest(), "Flash14 residual input identity")
    payloads, views, bindings, graphs = prepare_graphs(args.pd, inputs, scratch, keys, block, order, add_residual=add_residual)
    require(sha256(args.native.read_bytes()).hexdigest() == args.native_sha256, "Flash14 provider identity")
    grants, _ = parse_grants(args.grants, {args.pd})
    raw = {name: (args.images / (name + ".bin")).read_bytes() for name in bindings}
    require({name: sha256(blob).hexdigest() for name, blob in raw.items()} == plan["images"] == pins,
            "Flash14 pinned image identity")
    require(sha256((args.images / "MIT-LICENSE").read_bytes()).hexdigest() == LICENSE_SHA256,
            "Flash14 upstream MIT notice identity")

    native = Native(args.native, replay=True, sdnn=True, mixed=True)
    try:
        native.open(grants)
        for key, view in views.items():
            length = view.size + 2 * len(GUARD)
            native.allocate(args.pd, view.allocation, length)
            native.upload(View(args.pd, view.allocation, 0, length), GUARD + payloads[key] + GUARD)
        for name, kernel in bindings.items():
            native.bind(args.pd, kernel, dict(sha256=pins[name], pc=0), raw[name], engine=engines[name])
        for commands in graphs.values():
            native.prevalidate(commands)
        runs = []
        launches = 2 + 3 * (keys // block) + int(add_residual)
        for mode in order:
            before = native.report()
            start = perf_counter_ns()
            native.execute(graphs[mode])
            elapsed = perf_counter_ns() - start
            after = native.report()
            counters = counter_delta(before, after)
            require(counters["launch_attempts"] == counters["launches"] == launches
                    and counters["waits"] == (launches if mode == "fenced" else 1)
                    and not any(counters[key] for key in ("d2h_bytes", "h2d_bytes", "copy_bytes", "code_h2d_bytes",
                                                         "code_d2h_bytes", "allocations", "releases", "bindings"))
                    and not any(after[key] for key in ("pending_mask", "ambiguous_mask", "failed")),
                    "Flash14 completion counters")
            runs.append(dict(mode=mode, host_launch_and_wait_ns=elapsed, counters=counters))
        downloads = {}
        for key, view in views.items():
            blob = native.download(View(args.pd, view.allocation, 0, view.size + 2 * len(GUARD)))
            require(blob[:len(GUARD)] == blob[-len(GUARD):] == GUARD, "Flash14 guard modified")
            downloads[key] = blob[len(GUARD):-len(GUARD)]
            if key[0] is None:
                require(downloads[key] == payloads[key], "Flash14 read-only input changed")
        outputs, metrics = {}, {}
        for mode in graphs:
            outputs[mode] = downloads[mode, "y"]
            require(downloads[mode, "ranges"] == q_peaks, "Flash14 device range differs from the FP16 oracle")
            metrics[mode] = compare_output(outputs[mode], expected, prefix)
            if add_residual:
                candidate = flash14_residual.oracle(outputs[mode])
                for name, gold in candidate.items():
                    require(downloads[mode, name] == gold, f"Flash14 residual graph oracle for {name}")
                metrics[mode]["residual_output_sha256"] = sha256(candidate["residual_y"]).hexdigest()
        require(len(set(outputs.values())) == 1, "Flash14 continuous result differs from fenced output")
    finally:
        if native.session:
            require(native.close() == 0 and not native.session, "Flash14 owner retained")
    args.out.mkdir(parents=True, exist_ok=True)
    for mode, output in outputs.items():
        arm = args.out / mode
        arm.mkdir()
        (arm / "y.bin").write_bytes(output)
        if add_residual:
            (arm / "residual.f32").write_bytes(downloads[mode, "residual_y"])
    medians = {mode: median(entry["host_launch_and_wait_ns"] for entry in runs if entry["mode"] == mode) for mode in graphs}
    report = dict(event="flash14_pass", pd=args.pd, keys=keys, block=block, visible=prefix,
                  paired_bitwise=len(outputs) == 2, outputs=metrics, median_ns=medians, runs=runs,
                  readback_mode=READBACK_MODE,
                  readback_run_index={mode: index for index, mode in enumerate(order)})
    if add_residual:
        report["residual_image_sha256"] = pins["rows"]
    payload = json.dumps(report)
    (args.out / "flash14.json").write_text(payload + "\n", encoding="utf-8")
    print(payload, flush=True)


def main():
    parser = ArgumentParser(description=__doc__)
    for item in ("native", "grants", "images", "plan"):
        parser.add_argument("--" + item, type=Path, required=True)
    parser.add_argument("--native-sha256", required=True)
    parser.add_argument("--pd", type=int, choices=(0, 1), required=True)
    parser.add_argument("--out", type=Path, default=Path.cwd())
    run(parser.parse_args())


if __name__ == "__main__":
    main()
