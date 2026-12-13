# SPDX-License-Identifier: Apache-2.0
"""Validate two linked builds, CL pack bytes and the eight SDNN engine traces."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from struct import pack
from types import SimpleNamespace

from compiler.v04 import multi17, multi17_three
from tensor.kl1_flow9.proof import LANE_DELAY, MAC_MASK, MAC_OPCODE, MASK, ONE, SELECTOR_MASK, dma_read, dma_span, ds_config
from tensor.kl1_isa8.admission import admit_linked, decode, require
from tensor.kl1_rows12.proof import DMA, Memory, walk as walk_cl
from tensor.kl1_stream16.proof import BASES, BRANCHES, CL_KNOWN, PRODUCT_KNOWN, digest, run_product


PINS = Path(__file__).with_name("images.json")
SMOKE = ((2, 2048, 64, 2048), (4, 128, 64, 256))
MODEL = ((2, 2048, 192, 2048), (4, 2048, 192, 2176), (4, 6144, 64, 6272))
HOLDOUT = ((4, 2432, 128, 2688),)


def linked(directory, name, *, three=False):
    pins = PINS.with_name("images_three.json") if three else PINS
    implementation = multi17_three if three else multi17
    identity = json.loads(pins.read_bytes())[name]
    prefix = "packed" if name == "pack" else "product"
    source = Path(__file__).with_name(prefix + ("_three.xpu" if three else ".xpu"))
    require(digest(source.read_bytes()) == identity["source"], "multi17 source changed")
    require(not (directory / "a").samefile(directory / "b"), "multi17 needs independent cold builds")
    builds = []
    for side in ("a", "b"):
        artifacts = {ext: (directory / side / f"{name}.{ext}").read_bytes() for ext in ("bin", "elf", "ll", "asm")}
        prefix = f"/out/{side}/{name}.elf:".encode()
        require(artifacts["asm"].count(prefix) == 1, "multi17 disassembler identity")
        artifacts["asm"] = artifacts["asm"].replace(prefix, f"/out/a/{name}.elf:".encode())
        require(all(digest(blob) == identity[ext] for ext, blob in artifacts.items()), "multi17 cold artifact mismatch")
        builds.append(artifacts)
    require(builds[0] == builds[1] and identity["bin"] == implementation.IMAGE_PINS[name], "multi17 double build identity")
    artifacts = builds[0]
    raw, listing = artifacts["bin"], artifacts["asm"].decode("ascii")
    admit_linked(artifacts["elf"], listing, image=raw, engine="cl" if name == "pack" else "sdnn")
    code = {}
    for pc, instruction in decode(raw, listing, section="KERNEL").items():
        op = instruction["op"]
        word = int.from_bytes(bytes.fromhex(instruction["bytes"]), "little")
        operands = instruction["operands"].partition("<")[0].strip()
        args = tuple(arg.strip() for arg in operands.split(",")) if operands else ()
        known = CL_KNOWN if name == "pack" else PRODUCT_KNOWN
        require(op in known and DMA.get(word & 0xfc000000) == (op if op in DMA.values() else None),
                f"multi17 unexpected {name} instruction {pc:#x} {op}")
        if name == "product":
            require(MAC_OPCODE.get(word & MAC_MASK) == (op if op in MAC_OPCODE.values() else None),
                    "multi17 SDNN machine class differs from listing")
        if op in ("mm", "mm_cfg"):
            selector = (word & SELECTOR_MASK) >> 6
            require(selector == int(args[-1], 0) and selector in ((16,) if op == "mm" else (0, 1, 2)),
                    "multi17 W8 MAC selector")
        if op == "mfence":
            require(word == 0xfc000002, "multi17 DMA fence encoding")
        if op == "cfg_haddr":
            require(word & 0xfc00003f == 0xfc000006, "multi17 aperture encoding")
        code[pc] = op, args
    frame = identity["frame"]
    require(code[12] == ("addi", ("sp", "sp", str(-frame))), "multi17 static scalar stack frame")
    for pc, (op, args) in code.items():
        if op in BRANCHES or op == "j":
            target = pc + int(args[-1], 0)
            require(target >= 4 and target in code, "multi17 branch leaves KERNEL")
    return raw, code, frame


def prove_pack(code, frame, tokens, groups, *, implementation=multi17):
    spans = implementation.pack_spans((tokens, groups))
    values = tuple((((i * 37) % 257 - 128) / 256) * 2.0 ** ((i // 1024) % 12 - 6) for i in range(spans[0] // 4))
    raw = pack(f"<{len(values)}f", *values)
    bases = BASES[:3]
    invalid = bytearray(raw)
    offset = (groups * 32 + min(groups * 32 - 1024, 1024)) * 4
    invalid[offset:offset + 4] = pack("<f", float("inf"))
    for payload in (raw, bytes(invalid)):
        mem = Memory(SimpleNamespace(spans=spans), bases, (payload,))
        reads = []
        for cluster in range(4):
            for lane in range(16):
                moves = walk_cl(code, frame, (tokens, groups), bases, cluster, lane, mem)
                reads.extend((address, size) for op, address, size in moves if op == "l_gm2lm")
        expected = implementation.packed_reference(payload, tokens, groups)
        require(len(mem.written) * 4 == sum(map(len, expected))
                and tuple(map(bytes, mem.outputs.values())) == expected, "multi17 CL activation or fail-zero bytes")
        require(sorted(reads) == [(bases[0] + i * 4096, 4096) for i in range(spans[0] // 4096)],
                "multi17 CL must read each token slice only once")


def expected_events(shape, bases, cluster, lane, exponents, valid, *, three=False):
    tokens, n, groups, pitch = shape
    x, w, scale_ptr, meta, y = bases
    slices = groups // 32
    digits = 4 if three else 2
    rows = digits * tokens
    units = n // 128 * slices
    if lane == 0:
        yield from dma_read(5, x, ((groups - 1) * rows + 32) * 32, 0, 64, 64)
        yield from ds_config(0, 32, 0)
        for g in range(groups):
            src, dst = rows * 32 * g, 1024 * g
            yield 0, "shuffle_batch", (32, src, dst, 1)
            yield 0, "shuffle_batch", (32, src + 512, dst + 1, 1)
    if lane == 5:
        yield "meta", meta, tokens * slices * 64
    for step in range(units + 5):
        yield "sync", ()
        unit = step - LANE_DELAY[lane]
        if not 0 <= unit < units:
            continue
        tile, stripe = divmod(unit, slices)
        col = 128 * tile + 32 * cluster
        slot = unit % 2
        last = stripe == slices - 1
        weights, product, scale_dma = slot * 32768, slot * 32768, slot * 8192
        scales, out = 65536 + unit % 3 * 32768, slot * 4096
        if lane == 0:
            yield from dma_read(5, w + (col * groups + stripe * 1024) * 32, 32768, weights, 64, 64)
        elif lane == 1:
            yield from dma_read(6, scale_ptr + 2 * (col * groups + stripe * 1024), 2048, scale_dma, 256, 16)
        elif lane == 2:
            yield from ds_config(0, 32, 0)
            yield 0, "shuffle_coa", (1024, weights, weights, 2)
            yield 0, "shuffle_coa", (1024, weights + 16, weights + 1, 2)
        elif lane == 3:
            yield from ds_config(1, 32, 2)
            for group in range(32):
                src, dst = scale_dma + group * 128, scales + group * 128 * rows
                for row in range(rows):
                    yield 1, "shuffle_coa", (1, src, dst + row * 64, 4)
                    yield 1, "shuffle_coa", (1, src + 64, dst + (row + rows) * 64, 4)
        elif lane == 4:
            for args in ((0, 1, 0, 2), (0, ONE, 0, 1), (rows, 32, rows, 0)):
                yield 2, "mm_cfg", args
            for group in range(32):
                yield 2, "mm", (product + group * 128 * rows, (stripe * 32 + group) * 1024, weights + group * 1024, 16)
        elif lane == 5:
            temp, acc, piece = 163840, 196608, 197120
            for val, selector in ((0, 10), (0, 0), (16, 1)):
                yield 3, "ew_cfg", (val, 0, 0, selector)
            yield 3, "ewcoeff_cfg", (0, 0, ONE, 0)
            yield 3, "ew_cfg", (16 * rows, 0, 0, 2)
            for i in range(4):
                offset = i * 16 * rows * 64
                yield 3, "dsmul", (temp + offset, product + offset, scales + offset, 1)
            yield 3, "ewcoeff_cfg", (ONE, ONE, 0, 0)
            yield 3, "ew_cfg", (2 * rows, 0, 0, 2)
            for group in range(1, 32):
                yield 3, "dsmadd", (temp, temp, temp + group * 128 * rows, 1)
            yield 3, "ew_cfg", (1, 0, 0, 2)
            dst = acc if stripe == 0 else piece
            for token in range(tokens):
                exponent = exponents[token][stripe] + 127
                hi, lo = (exponent << 23, (exponent - 7) << 23) if valid[token] else (0, 0)
                yield 3, "ewcoeff_cfg", (hi, lo, 0, 0)
                first = temp + digits * token * 64
                yield 3, "dsmadd", (dst + token * 64, first, first + 64, 1)
                yield 3, "dsmadd", (dst + (tokens + token) * 64, first + rows * 64, first + (rows + 1) * 64, 1)
                if three:
                    fine = (exponent - 14) << 23 if valid[token] else 0
                    yield 3, "ewcoeff_cfg", (ONE, fine, 0, 0)
                    yield 3, "dsmadd", (dst + token * 64, dst + token * 64, first + 128, 1)
                    second = dst + (tokens + token) * 64
                    yield 3, "dsmadd", (second, second, first + (rows + 2) * 64, 1)
            yield 3, "ew_cfg", (2 * tokens, 0, 0, 2)
            if stripe:
                yield 3, "ewcoeff_cfg", (ONE, ONE, 0, 0)
                yield 3, "dsmadd", (acc, acc, piece, 1)
            if last:
                yield 3, "ewcoeff_cfg", (ONE, 0, 0, 0)
                yield 3, "dsmadd", (out, acc, acc, 0)
        elif lane == 6 and last:
            yield 4, "rs_cfg", (0, 1, 2, 1)
            yield 4, "rs_cfg", (0, tokens, 0, 3)
            yield 4, "rs_row", (16, out, out, 16)
            yield 4, "rs_row", (16, out + tokens * 64, out + 64, 16)
        elif lane == 7 and last:
            address = y + col * 4
            dma_span(address, (tokens - 1) * pitch * 4 + 128)
            yield 7, "l2_mov_cfg", (address >> 32, 256, 0, 0)
            yield 7, "l2_mov_2d_cfg", (pitch * 4, 128, tokens, 0)
            yield 7, "l2_mov", (address & MASK, out, 128, 4)
    yield "sync", ()


def prove_product(code, frame, shape, invalid_token=None, *, three=False):
    tokens, n, groups, _ = shape
    implementation = multi17_three if three else multi17
    for ptr, size in zip(BASES, implementation.product_spans(shape), strict=True):
        dma_span(ptr, size)
    # Two MAC slots, three scale slots and one EW scratch slot have independent lifetimes.
    row_count = (4 if three else 2) * tokens
    require(32 * 128 * row_count <= 32768 and groups * 1024 <= 512 << 10 and
            (groups - 1) * row_count * 32 + 1024 <= 64 << 10 and 197120 + 128 * tokens <= 256 << 10,
            "multi17 SRAM aperture")
    slices = groups // 32
    exponents = [tuple((3 * t + 5 * s) % 17 - 9 for s in range(slices)) for t in range(tokens)]
    status = tuple(word for t, row in enumerate(exponents) for s, e in enumerate(row)
                   for word in (e & MASK, int(t == invalid_token and s == slices - 1), *(0,) * 14))
    valid = [t != invalid_token for t in range(tokens)]
    counts = Counter()
    for cluster in range(4):
        for lane in range(8):
            observed = run_product(code, frame, shape, BASES, cluster, lane, status)
            expected = list(expected_events(shape, BASES, cluster, lane, exponents, valid, three=three))
            require(len(observed) == len(expected), f"multi17 {shape} role {lane} event count mismatch")
            for i, (actual, target) in enumerate(zip(observed, expected, strict=True)):
                require(actual == target, f"multi17 {shape} role {lane} event {i}: {actual} != {target}")
                counts[actual[1] if isinstance(actual[0], int) else actual[0]] += 1
    require(counts["mm"] == n * groups // 32 and counts["l2_mov_2d_cfg"] == n // 32,
            "multi17 shared weight reuse or output count")
    return dict(counts)


def verify_rejections(code, frame, *, three=False):
    shape = (2 if three else 4, 128, 64, 256)
    cases = [(s, BASES, 4, 8) for s in ((1, 128, 64, 256), (4, 129, 64, 256), (2, 128, 33, 256), (4, 256, 64, 128))]
    cases.extend(((shape, (*BASES[:-1], 0x5ffffffc0), 4, 8), (shape, BASES, 3, 8), (shape, BASES, 4, 7)))
    if three:
        cases.append(((4, 128, 64, 256), BASES, 4, 8))
    for s, bases, clusters, cores in cases:
        for lane in range(cores):
            require(not run_product(code, frame, s, bases, 0, lane, (), cores=cores, clusters=clusters),
                    "multi17 unsafe launch issued device instructions")


def admit(directory, shapes, *, three=False):
    implementation = multi17_three if three else multi17
    pack_bin, pack_code, pack_frame = linked(directory, "pack", three=three)
    product_bin, product_code, product_frame = linked(directory, "product", three=three)
    for tokens, groups in sorted({(shape[0], shape[2]) for shape in shapes}):
        prove_pack(pack_code, pack_frame, tokens, groups, implementation=implementation)
    for shape in shapes:
        prove_product(product_code, product_frame, shape, three=three)
    prove_product(product_code, product_frame, (2 if three else 4, 128, 64, 256), invalid_token=1, three=three)
    verify_rejections(product_code, product_frame, three=three)
    return dict(pack=pack_bin, product=product_bin)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--three", action="store_true")
    args = cli.parse_args()
    shapes = SMOKE + MODEL + HOLDOUT
    if args.three:
        shapes = tuple((2, *shape[1:]) for shape in shapes)
    admitted = admit(args.directory, shapes, three=args.three)
    print(json.dumps(dict(shapes=shapes, images={name: digest(payload) for name, payload in admitted.items()})))
