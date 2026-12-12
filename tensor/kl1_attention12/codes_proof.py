# SPDX-License-Identifier: Apache-2.0
"""Prove fused attention codes against the separately linked FP32 path."""

from argparse import ArgumentParser
import json
from pathlib import Path
from struct import pack_into, unpack_from
import sys

from tensor.kl1_isa8.admission import require
from .codes_contract import physical_codes, quantize
from .contract import BASES, CLUSTERS, CORES, U32, layout_fixture
from .proof import STACK, digest, expected, linked, replay as replay_fp32, walk


ADDRESSES = BASES[:3]


class Transfers:
    def __init__(self, bases, inputs, spans):
        self.bases, self.inputs = bases, inputs
        self.outputs = [bytearray(span) for span in spans[1:]]
        self.writers = [set(), set()]

    def read(self, address, size):
        offset = address - self.bases[0]
        require(0 <= offset <= len(self.inputs) - size, "fused attention input DMA extent")
        return unpack_from(f"<{size // U32.size}I", self.inputs, offset)

    def write(self, address, words):
        size = U32.size * len(words)
        for base, output, written in zip(self.bases[1:], self.outputs, self.writers, strict=True):
            offset = address - base
            if 0 <= offset <= len(output) - size:
                blocks = set(range(offset, offset + size, 64))
                require(offset % 64 == size % 64 == 0 and not written & blocks,
                        "fused attention output alignment or overlap")
                written.update(blocks)
                pack_into(f"<{len(words)}I", output, offset, *words)
                return
        raise ValueError("fused attention output DMA extent")


def schedule(shape, pair, bases, inputs):
    if pair >= 16:
        return []
    first = pair * 2
    rows = shape.attention.rows
    events = []
    for row in range(first, min(rows, first + 2)):
        events.extend(expected(shape.attention, row, (bases[0], bases[1]), (inputs,), "group_rows")[:-1])
    events.append(("s_lm2gm", bases[1] + pair * 64, 64))
    if first < rows:
        events.append(("s_lm2gm", bases[2] + first * 64, min(2, rows - first) * 64))
    return events


def replay(code, reference_code, shape, inputs):
    transfer = Transfers(ADDRESSES, inputs, shape.spans)
    events, steps = 0, 0
    for cluster in range(CLUSTERS):
        for lane in range(CORES):
            actual, length = walk(code, shape.scalars, ADDRESSES, cluster, lane, transfer, layout="group_codes")
            require(actual == schedule(shape, lane * CLUSTERS + cluster, ADDRESSES, inputs),
                    "fused attention pair DMA schedule")
            events += len(actual)
            steps = max(steps, length)
    require(tuple(map(len, transfer.writers)) == (16, shape.attention.rows), "fused attention output coverage")
    _, fp32 = replay_fp32(reference_code, shape.attention, (inputs,), layout="group_rows", capture=True)
    target = quantize(shape, fp32)
    actual = tuple(map(bytes, transfer.outputs))
    for name, output, reference in zip(("codes", "status"), actual, target, strict=True):
        diff = next((i for i, pair in enumerate(zip(output, reference, strict=True)) if pair[0] != pair[1]), None)
        require(diff is None, f"attention fused {name} differs at byte {diff}")
    invalid_rows = sum(U32.unpack_from(actual[1], offset)[0] != 0 for offset in range(0, len(actual[1]), 64))
    return dict(codes_sha256=digest(actual[0]), status_sha256=digest(actual[1]),
                dma_events=events, longest_worker_steps=steps, invalid_rows=invalid_rows), actual


def reject_invalid(code):
    nominal = physical_codes((1, 1, 0, 32))
    inputs, = layout_fixture(nominal.attention, "group")
    bad = (((0, 1, 0, 32), ADDRESSES, 4, 16), ((33, 1, 0, 32), ADDRESSES, 4, 16),
           ((1, 0, 0, 32), ADDRESSES, 4, 16), ((1, 33, 0, 32), ADDRESSES, 4, 16),
           ((17, 2, 0, 32), ADDRESSES, 4, 16), ((1, 1, 2, 32), ADDRESSES, 4, 16),
           ((1, 1, 0, 64), ADDRESSES, 4, 16), (nominal.scalars, (ADDRESSES[0], 0x2ffffffc0, ADDRESSES[2]), 4, 16),
           (nominal.scalars, (ADDRESSES[0] + 4, *ADDRESSES[1:]), 4, 16), (nominal.scalars, ADDRESSES, 1, 16),
           (nominal.scalars, ADDRESSES, 4, 8))
    for fields, bases, clusters, cores in bad:
        bus = Transfers(bases, inputs, nominal.spans)
        events, _ = walk(code, fields, bases, 0, 0, bus, clusters=clusters, cores=cores, layout="group_codes")
        require(not events, "invalid fused attention launch did DMA")
    return len(bad)


def verify(build, reference_build, shapes, variants=("normal", "poison")):
    code, identity = linked(Path(build), "group_codes")
    reference_code, reference_identity = linked(Path(reference_build), "group_rows")
    runs = []
    for fields in shapes:
        shape = physical_codes(fields)
        cases = {}
        for kind in variants:
            inputs, = layout_fixture(shape.attention, "group", kind)
            cases[kind], _ = replay(code, reference_code, shape, inputs)
        runs.append(dict(shape=shape.scalars, spans=shape.spans, fixtures=cases))
    return dict(layout="group_codes", image_sha256=identity.image_sha256, image_bytes=identity.image_bytes,
                reference_image_sha256=reference_identity.image_sha256, decoded_words=identity.decoded_words,
                lm_frame=STACK["group_codes"], rejected=reject_invalid(code), runs=runs)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path)
    cli.add_argument("reference_build", type=Path)
    cli.add_argument("--shape", type=int, nargs=4, action="append", required=True)
    cli.add_argument("--stress", action="store_true")
    args = cli.parse_args()
    variants = ("normal", "poison", "stress") if args.stress else ("normal", "poison")
    try:
        result = verify(args.build, args.reference_build, args.shape, variants)
    except (OSError, ValueError, KeyError, IndexError) as error:
        print(f"fused attention rejected: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
