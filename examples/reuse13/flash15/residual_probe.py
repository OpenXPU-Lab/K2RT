# SPDX-License-Identifier: Apache-2.0
"""Probe paired compact activations on the original Flash15 CPU graph."""

from argparse import ArgumentParser
from dataclasses import dataclass
from hashlib import sha256
import json
from math import fsum, sqrt
from struct import pack, unpack

from examples.reuse13.flash15.graph import CLASSES, ROW_SIZE, TOKENS, input_bytes, network
from compiler.v04.packed_math import prepare_weights
from compiler.v04.packed_residual15 import compile_resident_input, project_reference

from .oracle import Cpu, logical_output


def error(actual, expected):
    diff = tuple(a - b for a, b in zip(actual, expected, strict=True))
    return dict(relative_l2=sqrt(fsum(x * x for x in diff) / fsum(x * x for x in expected)),
                max_abs=max(map(abs, diff)), differing_words=sum(x != 0 for x in diff))


def physical_rows(data, n):
    return b"".join(pack(f"<{n}f", *data[i * n:(i + 1) * n]).ljust(ROW_SIZE, b"\0")
                    for i in range(TOKENS))


def weight_format(weight, mode):
    if mode == 16:
        return weight.raw
    half = pack("<e", 2.0 ** weight.exponent)
    rows = []
    for column in weight.codes:
        clipped = tuple(min(7, x) + 8 for x in column)
        for i in range(0, weight.k, 32):
            rows.append(half + bytes(a | (b << 4) for a, b in zip(clipped[i:i + 16], clipped[i + 16:i + 32], strict=True)))
    return b"".join(rows)


@dataclass(frozen=True)
class Activation:
    source: bytes
    a8: bytes


class OriginalContext(Cpu):
    def __init__(self, route, mode, perturbation):
        self.route, self.mode, self.perturbation = route, mode, perturbation
        self.projections = []

    def attention(self, parts):
        halves = super().attention(parts)
        return tuple(pack("<512f", *(x + self.perturbation for x in unpack("<512f", y))) for y in halves)

    def rows(self, x, n, shift, *, flags=0, residual=None):
        # These two attentional projections per block are the only zero-flag
        # width-128 requantizers. The FFN has the same shift but uses ReLU.
        if n == 128 and shift == -5 and flags == 0 and residual is not None:
            debiased, codes = super().rows(x, n, shift)
            return debiased, Activation(x, codes)
        return super().rows(x, n, shift, flags=flags, residual=residual)

    def project(self, activation, weight):
        if not isinstance(activation, Activation):
            return super().project(activation, weight)
        raw = weight_format(weight, self.mode)
        pair, exact = project_reference(activation.source, TOKENS, weight.k, raw, weight.n, self.mode, post_shift=5)
        low_bytes = super().project(activation.a8, weight)
        if self.mode == 18:
            # W4 changes just these weights. Use the matching W4 baseline.
            from compiler.v04.packed_residual15 import dot, raw_columns

            columns = raw_columns(raw, weight.n, weight.k, self.mode)
            values = tuple(tuple(x for g in range(weight.k // 32)
                                 for x in unpack("<32b", activation.a8[(g * TOKENS + row) * 32:(g * TOKENS + row + 1) * 32]))
                           for row in range(TOKENS))
            low = tuple(dot(a, w) for a in values for w in columns)
            low_bytes = physical_rows(low, weight.n)
        else:
            low = tuple(x for i in range(TOKENS)
                        for x in unpack(f"<{weight.n}f", low_bytes[i * ROW_SIZE:i * ROW_SIZE + weight.n * 4]))
        weight_spec = prepare_weights(raw, weight.n, weight.k, self.mode)
        plan, = compile_resident_input(activation.source, TOKENS, weight.k, self.mode, [weight_spec], [0])
        self.projections.append(dict(
            input_sha256=sha256(activation.source).hexdigest(), logical=[TOKENS, weight.k, weight.n],
            physical=[*plan[1][0].commands[0].arguments[-5:]], a8=error(low, exact), paired=error(pair, exact)))
        if self.route == "a8":
            return low_bytes
        return physical_rows(pair if self.route == "paired" else exact, weight.n)


def probe(mode, variant, perturbation):
    outputs, records = {}, {}
    size = TOKENS * CLASSES
    for route in ("a8", "paired", "exact"):
        for delta in (0, perturbation):
            cpu = OriginalContext(route, mode, delta)
            data = logical_output(network(cpu, input_bytes(variant)))
            outputs[route, delta] = unpack(f"<{size}f", data)
            if delta == 0:
                records[route] = dict(logits_sha256=sha256(data).hexdigest(), projections=cpu.projections)
    for route, record in records.items():
        record["controlled_flash_delta"] = error(outputs[route, perturbation], outputs[route, 0])
        record["against_unquantized_output_projection"] = error(outputs[route, 0], outputs["exact", 0])
    return dict(event="flash15_paired_activation_cpu", variant=variant, weight_mode=mode,
                artificial_max_delta=abs(perturbation), records=records)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--mode", type=int, choices=(16, 18), default=16)
    cli.add_argument("--input", choices=("base", "early", "late"), default="early")
    cli.add_argument("--perturbation", type=float, default=1e-7)
    args = cli.parse_args()
    if args.perturbation == 0:
        cli.error("use a nonzero perturbation")
    print(json.dumps(probe(args.mode, args.input, args.perturbation), indent=2))
