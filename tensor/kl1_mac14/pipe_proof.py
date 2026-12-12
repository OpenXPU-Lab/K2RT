# SPDX-License-Identifier: Apache-2.0
"""Admit the eight-role MAC image and replay its linked engine schedule."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
import json
from operator import xor
from pathlib import Path

from compiler.v04.mac14_pipe import batch_spans, product_spans
from tensor.kl1_flow9.proof import (ENGINES, KNOWN, LANE_DELAY, MAC_MASK, MAC_OPCODE, MASK, ONE,
                                   SELECTOR_MASK, digest, dma_read, dma_span, ds_config, walk)
from tensor.kl1_isa8.admission import admit_linked, decode, require
from .proof import BASES, BRANCHES, SCALAR as MAC_SCALAR


PINS = {
    "xpu": "12abb029c6d09c8d3e92e34c3f29de9beb7d33659ab33aa8de2af13474b6a0c4",
    "bin": "aeac250fd21721d92f2286116fe658e64a30e913a5f708352fdb5f3898ea0507",
    "elf": "08265dd45057fbf67a2c9252a7564da6b8a47141ca52ee1b020bb3f8b7d3980c",
    "ll": "3b88c912003190c085e3ded4c3787f8aa26032d29a5b496a38ba31d5f5a8753c",
    "asm": "6e3d3a11e8cb9afa87a851b0e2abdcdecea0e2f7e44df3ba57d6f8b85f85751b",
}
BATCH_PINS = {
    "xpu": "5d47e7361f1f65960d2bb3faa58b1cb9ac61c3c5a101244cdd8bee772e98883f",
    "bin": "cf34ddbfcab202e94872a43b09c2d5666d74cbecbad52edeb09119fe1012d7b6",
    "elf": "626b3c9824868680e5f8117ca1f6dbcb28b630965f9a5511128b11ccc7a652f5",
    "ll": "cf8a5937bd6a023370e5b61404b39911c673e6b66f030a4a4e12be0441c6fe6b",
    "asm": "15a95eeb222ac70ba7e6f53d4f9abca9736e7dbc99a21926a08b072f34ebfd29",
}
DUAL_PINS = {
    "xpu": "1fd07250ce348f737acd242365daae10a3af83c95f637bce147ce417e5f5925f",
    "bin": "2723903556b3335f22066cda4e9bf32f9aec8a9e96ac762550ebe73c13564eae",
    "elf": "7999bdde6421188edb706e6d38f67b59843372a90def109a9ab0530a31d47272",
    "ll": "c368af9d2c721910ed7997120b498539fe158d02cd841a7a9c138c3a374cc846",
    "asm": "a6be7e2a02032f643b77bad8e5002a0e213a4af807c26d6ba66c28d894b96dda",
}
OWNERS = dict(ENGINES, shuffle_batch=(0, 1))
SCALAR = dict(MAC_SCALAR, xor=xor, xori=xor)


def linked(directory, *, variant="pipe"):
    directory = Path(directory)
    pins, frame = {"pipe": (PINS, 64), "batch": (BATCH_PINS, 64), "dual": (DUAL_PINS, 64)}[variant]
    require(digest(Path(__file__).with_name(f"product_{variant}.xpu").read_bytes()) == pins["xpu"], "MAC pipeline source")
    first, second = directory / "a", directory / "b"
    require(not first.samefile(second), "MAC pipeline requires separate build directories")
    outputs = []
    for side in (first, second):
        files = {}
        for ext in ("bin", "elf", "asm", "ll"):
            raw = (side / f"{variant}.{ext}").read_bytes()
            if ext == "asm":
                banner = f"/out/{side.name}/{variant}.elf:".encode("ascii")
                require(raw.count(banner) == 1, "MAC pipeline listing banner")
                raw = raw.replace(banner, f"/out/a/{variant}.elf:".encode("ascii"))
            require(digest(raw) == pins[ext], f"MAC pipeline identity {side.name}/{variant}.{ext}")
            files[ext] = raw
        outputs.append(files)
    require(outputs[0] == outputs[1], "MAC pipeline independent outputs differ")
    raw, listing = outputs[0]["bin"], outputs[0]["asm"].decode("ascii")
    identity = admit_linked(outputs[0]["elf"], listing, image=raw, engine="sdnn")
    code = {}
    for pc, row in decode(raw, listing, section="KERNEL").items():
        op = row["op"]
        require(op in KNOWN | SCALAR.keys() | BRANCHES.keys(), f"unreviewed MAC pipeline opcode {op}")
        word = int.from_bytes(bytes.fromhex(row["bytes"]), "little")
        require(MAC_OPCODE.get(word & MAC_MASK) == (op if op in MAC_OPCODE.values() else None),
                "MAC pipeline machine opcode")
        fields = row["operands"].partition("<")[0].strip()
        args = tuple(value.strip() for value in fields.split(",")) if fields else ()
        if op in MAC_OPCODE.values():
            mode = (word & SELECTOR_MASK) >> 6
            require(mode == int(args[-1], 0) and mode in ((16,) if op == "mm" else (0, 1, 2)),
                    "MAC pipeline machine selector")
        code[pc] = op, args
    require(code[0] == ("j", ("4",)) and code[12] == ("addi", ("sp", "sp", str(-frame))),
            "MAC pipeline entry or scalar LM frame")
    for pc, (op, args) in code.items():
        if op in BRANCHES.keys() | {"j"}:
            require(pc + int(args[-1]) in code and pc + int(args[-1]) >= 4, "MAC pipeline branch target")
    return raw, identity, code, frame


def timeline(n, k, bases, cluster, lane, *, batch=False, dual=False):
    a, w, y = bases
    group = 64 if batch else 32
    first = cluster * group
    if first >= n:
        return
    tiles = (n - first + 4 * group - 1) // (4 * group)
    panel = k * group
    require(panel <= (131072 if batch else 65536) and 3 * group * 4 <= 4096, "MAC pipeline bank extent")

    def turn(owner, source, destination, memory):
        yield owner, "shuffle_batch", (k, source, destination, memory)
        yield owner, "shuffle_batch", (k, source + 16 * k, destination + 1, memory)

    if lane == 0:
        yield from dma_read(5, a, k * 32, 0, 64, 64)
        yield from ds_config(0, k, 0)
        yield from turn(0, 0, 0, 1)

    for step in range(tiles + 5):
        yield "sync", ()
        tile = step - LANE_DELAY[lane]
        if not 0 <= tile < tiles:
            continue
        slot = tile % 2
        col = first + tile * 4 * group
        w_offset, product, output = slot * group * 2048, slot * 8192, slot * 4096
        if dual and lane < 2:
            require(col + group <= n, "MAC dual-port input outside weight array")
            yield from dma_read(5 + lane, w + (col + 32 * lane) * k, k * 32, slot * 65536, (64, 320)[lane], 64)
        elif dual and 2 <= lane < 4:
            port = lane - 2
            yield from ds_config(port, k, 0)
            yield from turn(port, slot * 65536, w_offset + port * 65536, 2)
        elif not dual and lane < 2 and lane == slot:
            require(col + group <= n, "MAC pipeline input outside weight array")
            yield from dma_read(5 + slot, w + col * k, panel, 0, (64, 320)[slot], 64)
        elif not dual and 2 <= lane < 4 and lane - 2 == slot:
            yield from ds_config(slot, k, 0)
            yield from turn(slot, 0, w_offset, 2)
            if batch:
                yield from turn(slot, 32 * k, w_offset + 65536, 2)
        elif lane == 4:
            for args in ((0, 1, 0, 2), (0, ONE, 0, 1), (3, k, 3, 0)):
                yield 2, "mm_cfg", args
            yield 2, "mm", (product, 0, w_offset, 16)
            if batch:
                yield 2, "mm", (product + 384, 0, w_offset + 65536, 16)
        elif lane == 5:
            for value, selector in ((0, 10), (0, 0), (16, 1), (3 * group // 16, 2)):
                yield 3, "ew_cfg", (value, 0, 0, selector)
            yield 3, "ewcoeff_cfg", (ONE, 0, 0, 0)
            yield 3, "dsmadd", (output, product, product, 0)
        elif lane == 6:
            yield 4, "rs_cfg", (0, 1, group // 16, 1)
            yield 4, "rs_cfg", (0, 3, 0, 3)
            for bank in range(group // 16):
                yield 4, "rs_row", (16, output + bank * 192, output + bank * 64, 16)
        elif lane == 7:
            address = y + col * 4
            dma_span(address, (2 * n + group) * 4)
            require(col + group <= n, "MAC pipeline output outside result array")
            yield 7, "l2_mov_cfg", (address >> 32, 256, 0, 0)
            yield 7, "l2_mov_2d_cfg", (n * 4, group * 4, 3, 0)
            yield 7, "l2_mov", (address & MASK, output, group * 4, 4)
    yield "sync", ()


def check_product(code, frame, n, k, bases=BASES, *, batch=False, dual=False):
    batch = batch or dual
    spans = (batch_spans if batch else product_spans)((n, k))
    bounds = sorted((base, base + span) for base, span in zip(bases, spans, strict=True))
    for base, end in bounds:
        dma_span(base, end - base)
    require(all(left[1] <= right[0] for left, right in zip(bounds, bounds[1:])), "MAC pipeline GM alias")
    counts = Counter()
    for cluster in range(4):
        for lane in range(8):
            actual = walk(code, frame, (n, k), bases, cluster, lane, scalar=SCALAR, branch=BRANCHES, engines=OWNERS)
            expected = list(timeline(n, k, bases, cluster, lane, batch=batch, dual=dual))
            require(len(actual) == len(expected), f"MAC pipeline {n}×{k}, cluster {cluster}, lane {lane}: event count")
            for i, (event, gold) in enumerate(zip(actual, expected, strict=True)):
                require(event == gold, f"MAC pipeline cluster {cluster}, lane {lane}, event {i}: {event} != {gold}")
                counts[event[1] if len(event) == 3 else event[0]] += 1
    require(counts["mm"] == n // 32, "MAC pipeline must write each output tile exactly once")
    return dict(counts)


def check_rejections(code, frame, *, batch=False):
    bad_shapes = ((0, 64), (33, 64), (131104, 64), (96, 32), (96, 2050), (96, 2112))
    nominal = (192, 2048)
    if batch:
        bad_shapes += ((32, 2048), (96, 2048))
    cases = [(shape, BASES, 4, 8) for shape in bad_shapes]
    cases += [(nominal, BASES, 3, 8), (nominal, BASES, 4, 1),
              (nominal, (0, *BASES[1:]), 4, 8), (nominal, (BASES[0] + 4, *BASES[1:]), 4, 8),
              (nominal, (*BASES[:-1], 0x3ffffffc0), 4, 8), (nominal, (*BASES[:-1], 0x1030000100), 4, 8)]
    for shape, bases, clusters, cores in cases:
        for lane in range(cores):
            events = walk(code, frame, shape, bases, 0, lane, clusters=clusters, cores=cores,
                          scalar=SCALAR, branch=BRANCHES, engines=OWNERS)
            require(not events, "invalid MAC pipeline request issued device commands")
    return len(cases)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--max", action="store_true")
    parser.add_argument("--variant", choices=("pipe", "batch", "dual"), default="pipe")
    args = parser.parse_args()
    batch = args.variant != "pipe"
    dual = args.variant == "dual"
    _, identity, code, frame = linked(args.build, variant=args.variant)
    shapes = (((64, 64), (192, 1024), (320, 1088), (384, 2048)) if batch
              else ((32, 64), (96, 1024), (160, 1088), (384, 2048)))
    if args.max:
        shapes += ((97920, 2048), (131072, 2048))
    results = [dict(shape=shape, commands=check_product(code, frame, *shape, batch=batch, dual=dual)) for shape in shapes]
    print(json.dumps(dict(identity=asdict(identity), port_roles=8, rejected=check_rejections(code, frame, batch=batch),
                          shapes=results), indent=2))


if __name__ == "__main__":
    main()
