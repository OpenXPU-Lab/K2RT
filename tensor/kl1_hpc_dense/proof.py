# SPDX-License-Identifier: Apache-2.0
"""Replay the dense projection's two linked engines and their GM boundaries."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from struct import Struct, pack
from types import SimpleNamespace

from tensor.kl1_flow9.proof import LANE_DELAY, MAC_MASK, MAC_OPCODE, MASK, ONE, SELECTOR_MASK, STACK_TOP
from tensor.kl1_flow9.proof import dma_read, dma_span, ds_config, walk
from tensor.kl1_isa8.admission import admit_linked, decode, require
from tensor.kl1_rows12.proof import ALU as CL_ALU, DMA, FP32, KNOWN as CL_KNOWN, Memory
from tensor.kl1_stream16.proof import BASES, BRANCHES, PRODUCT_KNOWN, SCALAR, digest

from . import contract
from .reference import finish_reference


SOURCE_PINS = {
    "product": "b02a49e0e628c44cbfc20baa27c5d1a5423f83ed8e8670ca65a417c4e5ea231f",
    "finish": "b0b608c5c1ef7fa8d85b5596a86e3a84687b7d695d9f662bd4bcad173062675f",
}
SMOKE = (28, 128, 64, 256)
PRODUCT_SCALAR = dict(SCALAR, nor=lambda a, b: ~(a | b))
F32, U32 = Struct("<f"), Struct("<I")


def linked(directory, name):
    require(digest(Path(__file__).with_name(f"{name}.xpu").read_bytes()) == SOURCE_PINS[name], "dense source identity")
    require(not (directory / "a").samefile(directory / "b"), "dense proof needs independent cold builds")
    copies = []
    for side in ("a", "b"):
        files = {ext: (directory / side / f"{name}.{ext}").read_bytes() for ext in ("bin", "elf", "ll", "asm")}
        marker = f"/out/{side}/{name}.elf:".encode()
        require(files["asm"].count(marker) == 1, "dense disassembler identity")
        files["asm"] = files["asm"].replace(marker, f"/out/a/{name}.elf:".encode())
        copies.append(files)
    files, other = copies
    require(files == other, "dense independent builds differ")
    cl = name == "finish"
    raw, listing = files["bin"], files["asm"].decode("ascii")
    admit_linked(files["elf"], listing, image=raw, engine="cl" if cl else "sdnn")
    ir = files["ll"]
    if cl:
        require(b'"unsafe-fp-math"="false"' in ir and not any(mark in ir for mark in
                (b"fadd fast", b"fmul fast", b"@llvm.fma", b"@llvm.fmuladd")), "dense finish FP32 contraction")
    code = {}
    for pc, insn in decode(raw, listing, section="KERNEL").items():
        op = insn["op"]
        word = int.from_bytes(bytes.fromhex(insn["bytes"]), "little")
        text = insn["operands"].partition("<")[0].strip()
        args = tuple(arg.strip() for arg in text.split(",")) if text else ()
        require(op in (CL_KNOWN | {"bge"} if cl else PRODUCT_KNOWN | {"nor"}),
                f"dense unexpected {name} opcode {pc:#x} {op}")
        require(DMA.get(word & 0xfc000000) == (op if op in DMA.values() else None), "dense GM transfer encoding")
        if op in FP32:
            require(word & 0xfc0007ff == FP32[op][0], "dense separate FP32 opcode")
        if op in ("mm", "mm_cfg"):
            selector = (word & SELECTOR_MASK) >> 6
            require(selector == int(args[-1], 0) and selector in ((16,) if op == "mm" else (0, 1, 2))
                    and MAC_OPCODE.get(word & MAC_MASK) == op, "dense W8 selector encoding")
        if op == "nor":
            require(word & 0xfc0007ff == 6, "dense NOR opcode")
        code[pc] = op, args
    op, args = code[12]
    require(op == "addi" and args[:2] == ("sp", "sp"), "dense static stack frame")
    frame = -int(args[2], 0)
    require(0 < frame <= 2048 and frame % 64 == 0, "dense LM stack extent")
    for pc, (op, args) in code.items():
        if op in BRANCHES or op == "j":
            require(pc + int(args[-1], 0) in code and pc + int(args[-1], 0) >= 4, "dense branch leaves KERNEL")
    return files, code, frame


def walk_finish(code, frame, scalars, bases, cluster, lane, memory, *, clusters=4, cores=16):
    params = (cluster, clusters, cores, *(word for ptr in bases for word in (ptr & MASK, ptr >> 32)), *scalars)
    registers, local, events = {"zero": 0}, {}, []
    pc, high, pending = 0, None, None

    def value(arg):
        return registers[arg] if arg[0].isalpha() else int(arg, 0)

    def put(name, word):
        if name != "zero":
            registers[name] = word & MASK

    def address(operand):
        offset, register = operand.removesuffix(")").split("(")
        return (int(offset, 0) + value(register)) & MASK

    def stack(operand):
        offset = address(operand)
        require(STACK_TOP - frame <= offset < STACK_TOP and offset % 4 == 0, "dense finish stack word extent")
        require(pending is None or not pending[0] <= offset < pending[1], "dense finish stack access races DMA")
        return offset

    for _ in range(1_000_000):
        op, args = code[pc]
        following = pc + 4
        if op == "ret":
            require(pending is None and registers.get("sp") == STACK_TOP, "dense finish retires before DMA")
            return events
        if op in BRANCHES:
            if BRANCHES[op](value(args[0]), value(args[1])):
                following = pc + value(args[2])
        elif op == "j":
            following = pc + value(args[0])
        elif op == "load_param":
            put(args[0], params[value(args[1])])
        elif op == "core_id":
            put(args[0], lane)
        elif op == "lw_lm":
            put(args[0], local[stack(args[1])])
        elif op == "sw_lm":
            local[stack(args[1])] = value(args[0])
        elif op == "cfg_haddr":
            require(pending is None, "dense finish aperture changed before DMA retirement")
            high = value(args[0])
        elif op in DMA.values():
            size, lm, low = value(args[0]), value(args[1]), address(args[2])
            require(pending is None and high is not None and high < 16 and 0 < size
                    and size % 64 == lm % 64 == low % 64 == 0 and low + size <= 1 << 32
                    and STACK_TOP - frame <= lm < lm + size <= STACK_TOP, "dense finish aligned DMA bounds")
            gm = high << 32 | low
            if op == "l_gm2lm":
                for i, word in enumerate(memory.read(gm, size)):
                    local[lm + 4 * i] = word
            else:
                memory.write(gm, [local[lm + i] for i in range(0, size, 4)])
            pending = lm, lm + size
            events.append((op, gm, size))
        elif op == "mfence":
            require(pending is not None, "dense finish fence has no DMA")
            pending = None
        elif op == "rset":
            require(pc == 4 and args == ("zero",), "dense finish register reset")
        elif op in FP32:
            a, b = (F32.unpack(U32.pack(value(arg)))[0] for arg in args[1:])
            put(args[0], U32.unpack(F32.pack(FP32[op][1](a, b)))[0])
        elif op == "andi" and args[0] == "zero" and args[2] == "0":
            pass
        else:
            a, b = value(args[1]), value(args[2])
            if op in ("sll", "srl", "sra"):
                require(b <= 31, "dense finish variable shift")
            put(args[0], CL_ALU[op](a, b))
        pc = following
    raise ValueError("dense finish scalar loop exceeded its replay bound")


def product_events(shape, bases, cluster, lane):
    m, n, g, _ = shape
    rows, slices, chunk_groups = contract.geometry(m, g)
    x, w, scale_base, partial = bases
    chunks = 32 // chunk_groups
    units = n // 128 * chunks
    group_bytes = rows * 32
    load = 32768 // group_bytes
    temp, acc, zero = 137216, 153600, 169984
    if lane == 0:
        yield from dma_read(5, x + g * group_bytes, rows * 64, 0, 64, 64)
        yield from ds_config(0, 32, 2)
        for row in range(rows):
            yield 0, "shuffle_coa", (1, row * 64, zero + row * 64, 4)
    for stripe in range(slices):
        if lane == 0:
            for start in range(0, 32, load):
                yield from dma_read(5, x + (stripe * 32 + start) * group_bytes, 32768, 0, 64, 64)
                yield from ds_config(0, 32, 0)
                for group in range(load):
                    for row in range(0, rows, 32):
                        src = group * group_bytes + row * 32
                        dst = start * group_bytes + src
                        yield 0, "shuffle_batch", (32, src, dst, 1)
                        yield 0, "shuffle_batch", (32, src + 512, dst + 1, 1)
        for step in range(units + 5):
            yield "sync", ()
            unit = step - LANE_DELAY[lane]
            if not 0 <= unit < units:
                continue
            tile, chunk = divmod(unit, chunks)
            col = tile * 128 + cluster * 32
            slot, final = unit % 2, chunk == chunks - 1
            weight, scale_dma, product = slot * 32768, slot * 8192, slot * 65536
            scales = 131072 + unit % 3 * 2048
            offset = col * g + (stripe * 32 + chunk * chunk_groups) * 32
            if lane == 0:
                yield from dma_read(5, w + offset * 32, chunk_groups * 1024, weight, 64, 64)
            elif lane == 1:
                yield from dma_read(6, scale_base + offset * 2, chunk_groups * 64, scale_dma, 256, 16)
            elif lane == 2:
                yield from ds_config(0, 32, 0)
                yield 0, "shuffle_coa", (chunk_groups * 32, weight, weight, 2)
                yield 0, "shuffle_coa", (chunk_groups * 32, weight + 16, weight + 1, 2)
            elif lane == 3:
                yield from ds_config(1, 32, 2)
                for group in range(chunk_groups):
                    for half in (0, 64):
                        delta = group * 128 + half
                        yield 1, "shuffle_coa", (1, scale_dma + delta, scales + delta, 4)
            elif lane == 4:
                for args in ((0, 1, 0, 2), (0, ONE, 0, 1), (rows, 32, rows, 0)):
                    yield 2, "mm_cfg", args
                for group in range(chunk_groups):
                    yield 2, "mm", (product + group * 128 * rows, (chunk * chunk_groups + group) * group_bytes,
                                    weight + group * 1024, 16)
            elif lane == 5:
                for value, selector in ((0, 10), (0, 0), (16, 1)):
                    yield 3, "ew_cfg", (value, 0, 0, selector)
                for group in range(chunk_groups):
                    first = chunk == 0 and group == 0
                    target = acc if first else temp
                    yield 3, "ew_cfg", (rows, 0, 0, 2)
                    for half in range(2):
                        yield 3, "ewcoeff_cfg", (0, scales + group * 128 + half * 64, ONE, 2)
                        yield 3, "dsmul", (target + half * rows * 64, product + (group * 2 + half) * rows * 64, zero, 1)
                    if not first:
                        yield 3, "ewcoeff_cfg", (ONE, ONE, 0, 0)
                        if rows <= 64:
                            yield 3, "ew_cfg", (2 * rows, 0, 0, 2)
                        yield 3, "dsmadd", (acc, acc, temp, 1)
                        if rows > 64:
                            half = rows * 64
                            yield 3, "dsmadd", (acc + half, acc + half, temp + half, 1)
                if final:
                    yield 3, "ew_cfg", (rows, 0, 0, 2)
                    yield 3, "ewcoeff_cfg", (ONE, 0, 0, 0)
                    yield 3, "dsmadd", (0, acc, acc, 0)
                    half = rows * 64
                    yield 3, "dsmadd", (half, acc + half, acc + half, 0)
            elif lane == 6 and final:
                yield 4, "rs_cfg", (0, 1, 2, 1)
                yield 4, "rs_cfg", (0, rows, 0, 3)
                yield 4, "rs_row", (16, 0, 0, 16)
                yield 4, "rs_row", (16, rows * 64, 64, 16)
            elif lane == 7 and final:
                address = partial + (stripe * rows * n + col) * 4
                dma_span(address, (rows - 1) * n * 4 + 128)
                yield 7, "l2_mov_cfg", (address >> 32, 256, 0, 0)
                yield 7, "l2_mov_2d_cfg", (n * 4, 128, rows, 0)
                yield 7, "l2_mov", (address & MASK, 0, 128, 4)
        yield "sync", ()


def prove_product(code, frame, shape):
    m, n, g, _ = shape
    rows, slices, chunk = contract.geometry(m, g)
    args = shape[:3]
    bases = BASES[:4]
    for base, size in zip(bases, contract.product_spans(args), strict=True):
        dma_span(base, size)
    require(chunk * rows * 128 == 65536 and rows * 1024 <= 131072
            and 169984 + rows * 64 <= 178176 and rows * 128 <= 16384, "dense separate SRAM extents")
    # Same output slot may be reused after an N tile. The nearest other final
    # unit is at least two steps later, after the previous RS consumption.
    require(32 // chunk >= 2 and slices >= 1, "dense output lifetime")
    counts = Counter()
    for cluster in range(4):
        for lane in range(8):
            actual = walk(code, frame, args, bases, cluster, lane, scalar=PRODUCT_SCALAR, branch=BRANCHES)
            expected = product_events(shape, bases, cluster, lane)
            for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
                if a != b:
                    raise ValueError(f"dense product {shape} cluster {cluster} lane {lane} event {i}: {a} != {b}")
                counts[a[1] if type(a[0]) is int else a[0]] += 1
    require(counts["mm"] == n // 32 * g and counts["l2_mov_2d_cfg"] == n // 32 * slices,
            "dense one weight path and one partial output per tile per slice")
    return dict(counts)


def finish_events(shape, bases, cluster, lane, invalid):
    m, n, g, pitch = shape
    rows, slices, _ = contract.geometry(m, g)
    partial, meta, y = bases
    index = lane * 4 + cluster
    token = index % 32
    if token >= m:
        return
    yield "l_gm2lm", meta + token * slices * 64, slices * 64
    for col in range(index // 32 * 64, n, 128):
        if token != invalid:
            for stripe in range(slices):
                for digit in range(3):
                    yield "l_gm2lm", partial + ((stripe * rows + token * 4 + digit) * n + col) * 4, 256
        yield "s_lm2gm", y + (token * pitch + col) * 4, 256


def prove_finish(code, frame, shape):
    m, n, g, _ = shape
    rows, slices, _ = contract.geometry(m, g)
    spans = contract.finish_spans(shape)
    bases = BASES[:3]
    for base, size in zip(bases, spans, strict=True):
        dma_span(base, size)
    words = rows * n * slices
    payload = pack(f"<{words}f", *((i % 1021 - 510) / 16 for i in range(words)))
    outputs = []
    for invalid in (None, m - 1):
        meta = b"".join(pack("<iI56x", -80 + ((token * 21 + stripe * 57) % 145), int(token == invalid and stripe == slices - 1))
                        for token in range(m) for stripe in range(slices))
        memory = Memory(SimpleNamespace(spans=spans), bases, (payload, meta))
        instructions = 0
        for cluster in range(4):
            for lane in range(16):
                observed = walk_finish(code, frame, shape, bases, cluster, lane, memory)
                require(observed == list(finish_events(shape, bases, cluster, lane, invalid)), "dense finish DMA timeline")
                instructions += len(observed)
        result, = memory.outputs.values()
        require(len(memory.written) == m * n and bytes(result) == finish_reference(payload, meta, shape, sentinel=b"\x00"),
                "dense finish F32 arithmetic, skipped rows or pitch gap")
        outputs.append(dict(invalid_token=invalid, instructions=instructions, sha256=digest(result)))
    return outputs


def prove_rejections(product, product_frame, finish, finish_frame):
    product_bases, finish_bases = BASES[:4], BASES[:3]
    product_shape, finish_shape = SMOKE[:3], SMOKE
    product_cases = [(shape, product_bases, 4, 8) for shape in ((4, 128, 64), (28, 256, 33), (28, 6272, 64))]
    finish_cases = [(shape, finish_bases, 4, 16) for shape in ((4, 128, 64, 128), (28, 128, 64, 64),
                                                               (28, 128, 64, 65664), (28, 129, 64, 256))]
    for bad in (0, 0x100000041, 0x1ffffffc0, 0x1000000000):
        for index in range(4):
            product_cases.append((product_shape, (*product_bases[:index], bad, *product_bases[index + 1:]), 4, 8))
        for index in range(3):
            finish_cases.append((finish_shape, (*finish_bases[:index], bad, *finish_bases[index + 1:]), 4, 16))
    product_cases.extend(((product_shape, product_bases, 1, 8), (product_shape, product_bases, 4, 1)))
    finish_cases.extend(((finish_shape, finish_bases, 1, 16), (finish_shape, finish_bases, 4, 8)))
    for shape, bases, clusters, cores in product_cases:
        for cluster in range(clusters):
            for lane in range(cores):
                require(not walk(product, product_frame, shape, bases, cluster, lane, clusters=clusters, cores=cores,
                                 scalar=PRODUCT_SCALAR, branch=BRANCHES), "dense invalid product issued work")
    spans = contract.finish_spans(SMOKE)
    for shape, bases, clusters, cores in finish_cases:
        memory = Memory(SimpleNamespace(spans=spans), bases, (bytes(spans[0]), bytes(spans[1])))
        for cluster in range(clusters):
            for lane in range(cores):
                require(not walk_finish(finish, finish_frame, shape, bases, cluster, lane, memory,
                                        clusters=clusters, cores=cores), "dense invalid finish issued DMA")
    return len(product_cases) + len(finish_cases)


def admit(directory, shapes):
    product_files, product_code, product_frame = linked(directory, "product")
    finish_files, finish_code, finish_frame = linked(directory, "finish")
    cases = [dict(shape=list(shape), product=prove_product(product_code, product_frame, shape),
                  finish=prove_finish(finish_code, finish_frame, shape), cost=contract.cost_model(*shape))
             for shape in shapes]
    return dict(source=SOURCE_PINS,
                images={name: {ext: digest(data) for ext, data in files.items()}
                        for name, files in (("product", product_files), ("finish", finish_files))},
                cases=cases, frames={"product": product_frame, "finish": finish_frame},
                rejected_configurations=prove_rejections(product_code, product_frame, finish_code, finish_frame))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--shape", type=int, nargs=4, action="append", metavar=("M", "N", "GROUPS", "PITCH"))
    args = cli.parse_args()
    print(json.dumps(admit(args.directory, [tuple(shape) for shape in args.shape] if args.shape else (SMOKE,)), indent=2))
