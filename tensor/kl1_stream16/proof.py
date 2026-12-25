# SPDX-License-Identifier: Apache-2.0
"""Pin and replay both independently linked stream16 images offline."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from operator import mul, xor
from pathlib import Path
from struct import pack
from types import SimpleNamespace

from compiler.v04.stream16 import pack_spans, packed_reference, product_spans
from tensor.kl1_attention12.proof import INTEGER
from tensor.kl1_flow9.proof import (BRANCH, ENGINES, KNOWN, LANE_DELAY, MAC_MASK, MAC_OPCODE, MASK,
                                   ONE, SELECTOR_MASK, STACK_TOP, dma_read, dma_span, ds_config, signed)
from tensor.kl1_isa8.admission import admit_linked, decode, require
from tensor.kl1_rows12.proof import DMA, Memory, walk as walk_cl
from tensor.kl1_rows12.proof import KNOWN as CL_KNOWN


PINS = {
    "pack": (
        "packed.xpu", "d8bc78aaa8dd34fe6006b6f74fbf6de966ee8e6bbc56cef3e71a4821d8d4b476",
        "ab449b62ad617ba55774ae3ca2431c134b2b0fd7a3488b0371cdeb3c9ba661ce",
        "5919a1cf69546d766c54af8a0e5e270ca7c5004683a2975e551d4ac56bfc90ba",
        "ddce2dc6dd6bcc84e01112ac1085cb14252ce0efc7bebb25a357148c582ae56e",
        "4d5a4d0ec177a9985bebc35fbf0b2239442d7bb7e675ee3b1cb753a6f2e822d0", 4288),
    "product": (
        "product.xpu", "5ea536981575f8aed225f709d94e296ffdabfb26a9aeca5d3da67c3c27c7bd3d",
        "f5f3bf1adbc71b5a6c0b8dab7ab6346f9641708f7520e7a23046058259ab7eb1",
        "6fc431b6cac6e6e673450c290d415e7f3786b892e7a0f54bb71456a31b024ee0",
        "6d0257dfa517eb1443b4e7d0f391ec54e6e08381d3d19e6086f657fb2a988453",
        "87691015f59316d874f39aa658731a2375424e08c9459a6d0c482220dfd3f8d1", 512),
}
BASES = (0x101000040, 0x202000080, 0x3030000c0, 0x404000100, 0x505000140)
BRANCHES = dict(BRANCH, bge=lambda a, b: signed(a) >= signed(b))
SCALAR = dict(INTEGER, muli=mul, div=lambda a, b: signed(a) // signed(b),
              min=lambda a, b: min(signed(a), signed(b)), xor=xor, xori=xor)
PRODUCT_KNOWN = KNOWN | SCALAR.keys() | BRANCHES.keys() | {"cfg_haddr", "l_gm2lm", "mfence"}


def digest(raw):
    return sha256(raw).hexdigest()


def linked(directory, name):
    source, source_pin, *pins, frame = PINS[name]
    require(digest(Path(__file__).with_name(source).read_bytes()) == source_pin, "stream16 source identity")
    require(not (directory / "a").samefile(directory / "b"), "stream16 requires independent cold builds")
    builds = []
    for side in ("a", "b"):
        payloads = tuple((directory / side / f"{name}.{ext}").read_bytes() for ext in ("bin", "elf", "ll", "asm"))
        raw, elf, ir, listing = payloads
        stem = f"/out/{side}/{name}.elf:".encode()
        require(listing.count(stem) == 1, "stream16 decoder banner")
        listing = listing.replace(stem, f"/out/a/{name}.elf:".encode())
        require(tuple(map(digest, (raw, elf, ir, listing))) == tuple(pins), "stream16 image, IR or listing pin")
        builds.append((raw, elf, listing))
    require(builds[0] == builds[1], "stream16 cold outputs differ")
    raw, elf, listing = builds[0]
    text = listing.decode("ascii")
    identity = admit_linked(elf, text, image=raw, engine="cl" if name == "pack" else "sdnn")
    code = {}
    for pc, instruction in decode(raw, text, section="KERNEL").items():
        op = instruction["op"]
        word = int.from_bytes(bytes.fromhex(instruction["bytes"]), "little")
        args = instruction["operands"].partition("<")[0].strip()
        fields = tuple(part.strip() for part in args.split(",")) if args else ()
        if name == "pack":
            require(op in CL_KNOWN and DMA.get(word & 0xfc000000) == (op if op in DMA.values() else None),
                    f"stream16 pack opcode {op} at {pc:#x}")
        else:
            require(op in PRODUCT_KNOWN and MAC_OPCODE.get(word & MAC_MASK)
                    == (op if op in MAC_OPCODE.values() else None), f"stream16 SDNN opcode {op} at {pc:#x}")
            if op in ("mm", "mm_cfg"):
                mode = (word & SELECTOR_MASK) >> 6
                require(mode == int(fields[-1], 0) and mode in ((16, 18) if op == "mm" else (0, 1, 2)),
                        "stream16 MAC selector")
            if op == "l_gm2lm":
                require(DMA[word & 0xfc000000] == op, "stream16 metadata DMA encoding")
            if op == "mfence":
                require(word == 0xfc000002, "stream16 metadata fence encoding")
            if op == "cfg_haddr":
                require(word & 0xfc00003f == 0xfc000006, "stream16 metadata aperture encoding")
        code[pc] = op, fields
    require(code[12] == ("addi", ("sp", "sp", str(-frame))), "stream16 static scalar stack frame")
    for pc, (op, args) in code.items():
        if op in BRANCHES or op == "j":
            require(pc + int(args[-1], 0) in code and pc + int(args[-1], 0) >= 4, "stream16 branch leaves KERNEL")
    return raw, identity, code, frame


def prove_pack(code, frame, groups):
    spans = pack_spans((groups,))
    example = tuple((((i * 37) % 257 - 128) / 256) * 2.0 ** ((i // 1024) % 6 - 3)
                    for i in range(groups * 32))
    raw = pack(f"<{len(example)}f", *example)
    bounds = BASES[:3]
    output, metadata = packed_reference(raw, groups)
    profiles = [(raw, (output, metadata))]
    if groups == 64:
        disabled = bytes(4096) + raw[4096:]
        good_codes, good_meta = packed_reference(disabled, groups)
        invalid = pack("<f", float("inf")) + disabled[4:]
        profiles.append((invalid, (good_codes, pack("<II", 0, 1) + good_meta[8:])))
    for payload, expected in profiles:
        mem = Memory(SimpleNamespace(spans=spans), bounds, (payload,))
        reads = []
        for cluster in range(4):
            for lane in range(16):
                moves = walk_cl(code, frame, (groups,), bounds, cluster, lane, mem)
                reads.extend((at, size) for op, at, size in moves if op == "l_gm2lm")
        require(len(mem.written) * 4 == sum(map(len, expected))
                and tuple(map(bytes, mem.outputs.values())) == expected, "stream16 activation bytes")
        require(sorted(reads) == [(bounds[0] + s * 4096, 4096) for s in range(groups // 32)],
                "stream16 reads each activation slice once")


def run_product(code, frame, shape, pointers, cluster, lane, records, *, cores=8, clusters=4):
    params = (cluster, clusters, cores, *(word for base in pointers for word in (base & MASK, base >> 32)), *shape)
    reg, local, events = {"zero": 0}, {}, []
    pc, engine, high, pending = 0, None, None, None
    fenced, ew_pending = False, False

    def value(arg):
        return reg[arg] if arg[0].isalpha() else int(arg, 0)

    def put(name, word):
        if name != "zero":
            reg[name] = word & MASK

    def address(operand):
        offset, base = operand.removesuffix(")").split("(")
        return (int(offset, 0) + value(base)) & MASK

    def lm(operand):
        offset = address(operand)
        require(STACK_TOP - frame <= offset < STACK_TOP and offset % 4 == 0, "stream16 LM word outside frame")
        require(pending is None or not pending[0] <= offset < pending[1], "stream16 LM read before DMA fence")
        return offset

    for _ in range(900000):
        op, args = code[pc]
        next_pc = pc + 4
        if op == "ret":
            require(engine is None and pending is None and reg.get("sp") == STACK_TOP, "stream16 unsafe return")
            return events
        if op in BRANCHES:
            if BRANCHES[op](value(args[0]), value(args[1])):
                next_pc = pc + value(args[2])
        elif op == "j":
            next_pc = pc + value(args[0])
        elif op == "load_param":
            put(args[0], params[value(args[1])])
        elif op == "core_id":
            put(args[0], lane)
        elif op == "lw_lm":
            put(args[0], local[lm(args[1])])
        elif op == "sw_lm":
            local[lm(args[1])] = value(args[0])
        elif op == "cfg_haddr":
            require(engine is None and pending is None, "stream16 metadata aperture changed before retirement")
            high = value(args[0])
        elif op == "l_gm2lm":
            length, to, low = value(args[0]), value(args[1]), address(args[2])
            require(engine is None and pending is None and high is not None and high < 16
                    and 0 < length and length % 64 == to % 64 == low % 64 == 0
                    and STACK_TOP - frame <= to < to + length <= STACK_TOP, "stream16 metadata DMA bounds")
            gm = high << 32 | low
            start = gm - pointers[3]
            require(0 <= start <= len(records) * 4 - length and low + length <= 1 << 32,
                    "stream16 metadata read outside operand")
            for off in range(0, length, 4):
                local[to + off] = records[(start + off) // 4]
            pending = to, to + length
            events.append(("meta", gm, length))
        elif op == "mfence":
            require(pending is not None, "stream16 metadata fence without read")
            pending = None
        elif op == "lock":
            require(engine is None and pending is None, "stream16 nested or pending lock")
            engine, fenced = value(args[1]), False
        elif op == "xfence":
            require(engine is not None, "stream16 fence without engine")
            fenced, ew_pending = True, False
        elif op == "unlock":
            require(engine == value(args[1]) and fenced, "stream16 unlock before fence")
            engine = None
        elif op in ENGINES:
            require(engine in ENGINES[op] and not ew_pending, "stream16 wrong owner or pending EW command")
            events.append((engine, op, tuple(map(value, args))))
            ew_pending = op in ("dsmul", "dsmadd")
            fenced = False
        elif op == "sync":
            require(engine is None and pending is None, "stream16 synchronization before retirement")
            events.append(("sync", ()))
        elif op == "rset":
            require(pc == 4 and args == ("zero",), "stream16 register reset")
        elif op == "andi" and args[0] == "zero" and args[2] == "0":
            pass
        else:
            put(args[0], SCALAR[op](value(args[1]), value(args[2])))
        pc = next_pc
    raise ValueError("stream16 scalar loop exceeds proof limit")


def model(shape, bases, cluster, lane, exponents, valid=True):
    n, g_full, mode, post = shape
    x, w, s, meta, y = bases
    slices = g_full // 32
    count = n // 128 * slices
    dw = 32 if mode == 16 else 16
    if lane == 0:
        yield from dma_read(5, x, ((g_full - 1) * 4 + 32) * 32, 0, 64, 64)
        yield from ds_config(0, 32, 0)
        for g in range(g_full):
            yield 0, "shuffle_batch", (32, 128 * g, 1024 * g, 1)
            yield 0, "shuffle_batch", (32, 128 * g + 512, 1024 * g + 1, 1)
    if lane == 5:
        yield "meta", meta, slices * 64
    for step in range(count + 5):
        yield "sync", ()
        unit = step - LANE_DELAY[lane]
        if not 0 <= unit < count:
            continue
        tile, stripe = divmod(unit, slices)
        final = stripe == slices - 1
        col = 128 * tile + 32 * cluster
        slot, scale_slot = unit % 2, unit % 3
        weight, product, scales, out = slot * 32768, slot * 8192, 16384 + scale_slot * 8192, slot * 4096
        if lane == 0:
            yield from dma_read(5, w + (col * g_full + stripe * 1024) * dw, 1024 * dw, weight, 64, 64)
        elif lane == 1:
            yield from dma_read(6, s + 2 * (col * g_full + stripe * 1024), 2048, product, 256, 16)
        elif lane == 2:
            yield from ds_config(0, 32, 0)
            yield 0, "shuffle_coa", (32 * dw, weight, weight, 2)
            yield 0, "shuffle_coa", (32 * dw, weight + 16, weight + 1, 2)
        elif lane == 3:
            yield from ds_config(1, 32, 2)
            for group in range(32):
                for row in range(2):
                    yield 1, "shuffle_coa", (1, product + group * 128, scales + group * 256 + row * 64, 4)
                    yield 1, "shuffle_coa", (1, product + group * 128 + 64, scales + group * 256 + (row + 2) * 64, 4)
        elif lane == 4:
            for args in ((0, 1, 0, 2), (0, ONE, 0, 1), (2, 32, 2, 0)):
                yield 2, "mm_cfg", args
            for group in range(32):
                act = (stripe * 32 + group) * 1024
                yield 2, "mm", (product + group * 256, act, weight + group * 32 * dw, mode)
        elif lane == 5:
            temp, acc, piece = 40960, 49152, 49280
            for val, selector in ((0, 10), (0, 0), (16, 1), (128, 2)):
                yield 3, "ew_cfg", (val, 0, 0, selector)
            yield 3, "ewcoeff_cfg", (0, 0, ONE, 0)
            yield 3, "dsmul", (temp, product, scales, 1)
            yield 3, "ewcoeff_cfg", (ONE, ONE, 0, 0)
            yield 3, "ew_cfg", (4, 0, 0, 2)
            for group in range(1, 32):
                yield 3, "dsmadd", (temp, temp, temp + 256 * group, 1)
            yield 3, "ew_cfg", (1, 0, 0, 2)
            exponent = exponents[stripe] + post + 127
            yield 3, "ewcoeff_cfg", ((exponent << 23) if valid else 0, ((exponent - 7) << 23) if valid else 0, 0, 0)
            dst = acc if stripe == 0 else piece
            yield 3, "dsmadd", (dst, temp, temp + 64, 1)
            yield 3, "dsmadd", (dst + 64, temp + 128, temp + 192, 1)
            yield 3, "ew_cfg", (2, 0, 0, 2)
            if stripe:
                yield 3, "ewcoeff_cfg", (ONE, ONE, 0, 0)
                yield 3, "dsmadd", (acc, acc, piece, 1)
            if final:
                yield 3, "ewcoeff_cfg", (ONE, 0, 0, 0)
                yield 3, "dsmadd", (out, acc, acc, 0)
        elif lane == 6 and final:
            yield 4, "rs_cfg", (0, 1, 2, 1)
            yield 4, "rs_cfg", (0, 1, 0, 3)
            yield 4, "rs_row", (16, out, out, 16)
            yield 4, "rs_row", (16, out + 64, out + 64, 16)
        elif lane == 7 and final:
            address = y + col * 4
            yield 7, "l2_mov_cfg", (address >> 32, 256, 0, 0)
            yield 7, "l2_mov", (address & MASK, out, 128, 0)
    yield "sync", ()


def prove_product(code, frame, shape, *, valid=True):
    bounds = sorted((base, base + size) for base, size in zip(BASES, product_spans(shape), strict=True))
    for base, end in bounds:
        dma_span(base, end - base)
    require(all(first[1] <= second[0] for first, second in zip(bounds, bounds[1:])), "stream16 GM disjointness")
    exponents = (-8, -3, -7, -2, -5, 0)[:shape[1] // 32]
    records = tuple(word for i, e in enumerate(exponents) for word in (e & MASK, int(not valid and i == 0), *(0,) * 14))
    counts = Counter()
    for cluster in range(4):
        for lane in range(8):
            decoded = run_product(code, frame, shape, BASES, cluster, lane, records)
            expected = tuple(model(shape, BASES, cluster, lane, exponents, valid))
            require(len(decoded) == len(expected), f"stream16 lane {lane} event length: {len(decoded)} != {len(expected)}")
            for i, (actual, target) in enumerate(zip(decoded, expected, strict=True)):
                require(actual == target, f"stream16 {shape} role {lane} event {i} {actual} != {target}")
                counts[actual[1] if isinstance(actual[0], int) else actual[0]] += 1
    require(counts["mm"] == shape[0] * shape[1] // 32, "stream16 MAC tile count")
    return dict(counts)


def prove_rejections(code, frame):
    good = (128, 64, 16, 0)
    shape_cases = ((127, 64, 16, 0), (65664, 64, 16, 0), (128, 63, 16, 0), (128, 224, 18, 0),
                   (128, 64, 19, 0), (128, 64, 16, 17))
    cases = [(shape, BASES, 4, 8) for shape in shape_cases]
    cases += [(good, (0, *BASES[1:]), 4, 8), (good, (*BASES[:-1], 0x1000000000), 4, 8),
              (good, (*BASES[:-1], 0x5ffffffc0), 4, 8), (good, BASES, 3, 8), (good, BASES, 4, 7)]
    for shape, pointers, clusters, cores in cases:
        for lane in range(cores):
            require(not run_product(code, frame, shape, pointers, 0, lane, (), cores=cores, clusters=clusters),
                    "stream16 invalid launch issued device commands")


def admit(directory, shapes):
    pack_bin, _, pack_code, pack_frame = linked(directory, "pack")
    product_bin, _, product_code, product_frame = linked(directory, "product")
    for g in sorted({shape[1] for shape in shapes}):
        prove_pack(pack_code, pack_frame, g)
    for shape in shapes:
        prove_product(product_code, product_frame, shape)
    prove_product(product_code, product_frame, (128, 64, 16, 0), valid=False)
    prove_rejections(product_code, product_frame)
    return dict(pack=pack_bin, product=product_bin)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path)
    args = cli.parse_args()
    shapes = tuple((n, groups, mode, 0) for n in (2048, 6144) for groups in (64, 192) for mode in (16, 18))
    images = admit(args.build, shapes)
    print(json.dumps(dict(shapes=shapes, images={name: digest(raw) for name, raw in images.items()})))
