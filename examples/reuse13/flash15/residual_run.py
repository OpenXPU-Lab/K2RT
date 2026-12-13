# SPDX-License-Identifier: Apache-2.0
"""Compare two resident activation contracts in the full uncalibrated Flash15 graph."""

from argparse import ArgumentParser
from dataclasses import dataclass
import json
from pathlib import Path
from statistics import median
from struct import pack, unpack
from time import perf_counter_ns

from examples.reuse13.flash15.graph import CLASSES, MATRIX, ROW_SIZE, TOKENS, Graph, Weight, input_bytes, network
from compiler.v04.commands import Launch, View, check_launch
from compiler.v04.packed_math import KERNELS_COMPACT, prepare_weights
from compiler.v04.packed_residual15 import (dot, encode, merge_spans, pack_spans, project_reference, raw_columns,
                                           resident_sequence, tiles)
from examples.kl1_v04.harness import parse_grants
from examples.reuse13.flash14 import LICENSE_SHA256, require
from runtime.native import Native, counter_delta
from tensor.kl1_flow9.contract import MODE_BITS

from .__main__ import ENGINES, IMAGE_SHA256, NO_ACTIVITY, digest, place, readback
from .oracle import inspect
from .residual_probe import OriginalContext, error, physical_rows, weight_format
from .residual_pins import IMAGE_PINS


ORDER = ("a8", "paired", "paired", "a8")


@dataclass(frozen=True)
class Context:
    source: View
    a8: View | None


@dataclass(frozen=True)
class Projection:
    source: View
    encoded: View
    result: View
    weight: Weight
    scale_record: View | None = None
    partial: View | None = None


class ResidualGraph(Graph):
    def __init__(self, pd, x, route, mode, first_slot=0):
        self.route, self.mode, self.context = route, mode, []
        super().__init__(pd, x, first_slot)

    def add(self, family, kernel, arguments):
        if family != "compact":
            super().add(family, kernel, arguments)
            return
        canonical = self.bindings.setdefault(family, kernel)
        require((canonical.symbol, canonical.kinds, canonical.cluster_count, canonical.core_count)
                == (kernel.symbol, kernel.kinds, kernel.cluster_count, kernel.core_count), "paired compact ABI")
        launch = Launch(self.pd, kernel, arguments)
        check_launch(launch, kernel, self.capacity)
        self.launches.append(launch)

    def constant(self, data):
        # This graph retains the original uncalibrated projection contract.
        return self.zero

    def rows(self, source, n, shift, *, flags=0, residual=None):
        if n == 128 and shift == -5 and not flags and residual is not None:
            coded = super().rows(source, n, shift)[1] if self.route == "a8" else None
            return source, Context(source, coded)
        return super().rows(source, n, shift, flags=flags, residual=residual)

    def project(self, activation, weight):
        if not isinstance(activation, Context):
            return super().project(activation, weight)
        raw = weight_format(weight, self.mode)
        shard, = prepare_weights(raw, weight.n, weight.k, self.mode).shards
        weights = self.reserve(len(shard.w), data=bytes(shard.w))
        scales = self.reserve(len(shard.scales), data=bytes(shard.scales))
        matrix = self.reserve(MATRIX, tail=(32 - TOKENS) * ROW_SIZE if self.route == "a8" else 0)
        if self.route == "a8":
            kernel = KERNELS_COMPACT[tuple(MODE_BITS).index(self.mode)]
            self.add("compact", kernel, (activation.a8, weights, scales, matrix, TOKENS, 128, weight.k // 32, self.mode, 1))
            self.context.append(Projection(activation.source, activation.a8, matrix, weight))
            return matrix
        _, code_size, meta_size = pack_spans((TOKENS, weight.k, 128))
        partial_size, _, _ = merge_spans((TOKENS, 128, 5))
        packed, meta = self.reserve(code_size), self.reserve(meta_size)
        partial = self.reserve(partial_size, tail=(32 - 2 * TOKENS) * ROW_SIZE)
        ops = resident_sequence(self.pd, activation.source, packed, meta, weights, scales, partial, matrix,
                                (TOKENS, weight.k, 128, 128, self.mode, 5), self.capacity)
        for name, op in zip(("residual_pack", "compact", "residual_merge"), ops, strict=True):
            self.add(name, op.kernel, op.arguments)
        self.context.append(Projection(activation.source, packed, matrix, weight, meta, partial))
        return matrix


def projection_results(graph, read):
    records = []
    for projection in graph.context:
        weight = projection.weight
        source = read(projection.source)
        weights = weight_format(weight, graph.mode)
        columns = raw_columns(weights, weight.n, weight.k, graph.mode)
        paired, exact = project_reference(source, TOKENS, weight.k, weights, weight.n, graph.mode, post_shift=5)
        if graph.route == "paired":
            tile, = tiles(source, TOKENS, weight.k, graph.mode)
            require(read(projection.encoded) == tile.activations.tiles[0].x, "paired resident compact bytes")
            encoded = encode(source, TOKENS, weight.k)
            expected_metadata = b"".join(pack("<i", exponent).ljust(64, b"\0") for exponent in encoded.exponents)
            require(read(projection.scale_record) == expected_metadata, "paired resident scales/status")
            spans = tuple(row for group in zip(encoded.main, encoded.residual, strict=True) for row in group)
            partial = b"".join(pack(f"<{weight.n}f", *(dot(row, w) for w in columns)).ljust(ROW_SIZE, b"\0")
                               for row in spans)
            require(read(projection.partial) == partial, "paired native partial outputs")
            expected = paired
        else:
            codes = read(projection.encoded)
            activation = tuple(tuple(x for g in range(weight.k // 32)
                                     for x in unpack("<32b", codes[(g * TOKENS + row) * 32:(g * TOKENS + row + 1) * 32]))
                               for row in range(TOKENS))
            expected = tuple(dot(row, column) for row in activation for column in columns)
        require(read(projection.result) == physical_rows(expected, weight.n), "output projection local bytes")
        records.append(dict(input_sha256=digest(source), expected_vs_wide=error(expected, exact)))
    return records


def run(args):
    require(digest(args.native.read_bytes()) == args.native_sha256, "paired provider identity")
    require(digest((args.images / "MIT-LICENSE").read_bytes()) == LICENSE_SHA256, "paired upstream notice")
    specifications = dict(IMAGE_SHA256, **IMAGE_PINS)
    binaries = {name: (args.images / (name + ".bin")).read_bytes() for name in specifications}
    require({name: digest(blob) for name, blob in binaries.items()} == specifications, "paired images")
    grants, _ = parse_grants(args.grants, {args.pd})
    x = input_bytes(args.input)
    graphs, plans = {}, {}
    for index, route in enumerate(dict.fromkeys(ORDER)):
        graph = ResidualGraph(args.pd, x, route, args.mode, first_slot=512 * index)
        graphs[route] = graph
        plans[route] = place(graph)
    logical = {}
    for route in ("a8", "paired", "exact"):
        reference = network(OriginalContext(route, args.mode, 0), x)[:TOKENS * CLASSES * 4]
        logical[route] = unpack(f"<{TOKENS * CLASSES}f", reference)
    runs, blobs = [], []
    args.out.mkdir(parents=True)
    native = Native(args.native, replay=True, mixed=True, sdnn=True)
    engines = dict(ENGINES, residual_pack="cl", residual_merge="cl")
    try:
        native.open(grants)
        for route, (schedules, _, arena, storage) in plans.items():
            native.allocate(arena.owner, arena.allocation, arena.size)
            native.upload(arena, bytes(storage))
            for name, kernel in graphs[route].bindings.items():
                native.bind(args.pd, kernel, dict(pc=0, sha256=specifications[name]), binaries[name], engine=engines[name])
            native.prevalidate(schedules["continuous"])
        for route in ORDER:
            graph = graphs[route]
            schedules, translate, arena, storage = plans[route]
            native.upload(arena, bytes(storage))
            before = native.report()
            start = perf_counter_ns()
            native.execute(schedules["continuous"])
            elapsed = perf_counter_ns() - start
            after = native.report()
            counters = counter_delta(before, after)
            require(counters["launch_attempts"] == counters["launches"] == len(graph.launches) and counters["waits"] == 1
                    and not any(counters[k] for k in NO_ACTIVITY)
                    and not any(after[k] for k in ("pending_mask", "ambiguous_mask", "failed")), "paired timed graph")
            read = readback(graph, translate, native.download(arena))
            require(read(graph.input) == x, "paired model input changed")
            output, flash = inspect(graph, read)
            actual = unpack(f"<{TOKENS * CLASSES}f", output)
            full = error(actual, logical[route])
            wide = error(actual, logical["exact"])
            rows = projection_results(graph, read)
            require(route == "a8" or all(x["expected_vs_wide"]["relative_l2"] < 0.0002 for x in rows),
                    "paired live projection precision")
            blobs.append(output)
            runs.append(dict(route=route, elapsed_ns=elapsed, counters=counters, projections=rows, flash=flash,
                             full_vs_route_cpu=full, full_vs_wide=wide,
                             same_contract_envelope=full["relative_l2"] <= .03 and full["max_abs"] <= .08,
                             logits_sha256=digest(output)))
    finally:
        if native.session:
            require(native.close() == 0 and not native.session, "paired owner retained")
    require(blobs[0] == blobs[3] and blobs[1] == blobs[2], "paired A/B repeats disagree")
    for i, blob in enumerate(blobs):
        (args.out / f"logits-{i}.f32").write_bytes(blob)
    summary = {route: median(row["elapsed_ns"] for row in runs if row["route"] == route) for route in plans}
    return dict(event="flash15_paired_pass", inputs=args.input, mode=args.mode, pd=args.pd, runs=runs,
                median_ns=summary, original_tolerance_pass=all(row["same_contract_envelope"]
                                                                for row in runs if row["route"] == "paired"))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("native", "grants", "images", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--native-sha256", required=True)
    cli.add_argument("--pd", type=int, choices=(0, 1), default=0)
    cli.add_argument("--mode", type=int, choices=(16, 18), default=16)
    cli.add_argument("--input", choices=("base", "early", "late"), default="early")
    args = cli.parse_args()
    report = json.dumps(run(args), indent=2)
    (args.out / "report.json").write_text(report + "\n", encoding="ascii")
    print(json.dumps(json.loads(report)), flush=True)
