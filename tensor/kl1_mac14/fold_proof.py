# SPDX-License-Identifier: Apache-2.0
"""Replay the linked SDNN diagonals and original-order FP32 fold reducer."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from operator import truediv, mul, xor
from pathlib import Path
from struct import Struct

from compiler.v04.mac14_fold import DEPTH, product_spans, reduce_spans
from tensor.kl1_flow9.proof import (KNOWN, MAC_MASK, MAC_OPCODE, MASK, ONE, SELECTOR_MASK, STACK_TOP,
                                   LANE_DELAY, dma_read, ds_config, walk)
from tensor.kl1_isa8.admission import admit_linked, decode, require
from .pipe_proof import OWNERS
from .proof import BRANCHES, SCALAR
from .fold_fixture import F32, TERMS, reference


PINS = {
    "product": (
        "4257e960e3e49a2caaef4a234d8932938cd47b6accd7f4ad65f1fdf453431409",
        "b5ad136ab6f2139411fff00e078593d0c7517a59c1160d6851060fec8b6f2911",
        "49cce228040569527c20e84052416bcf3cb67ce7701d474732b10b6ae5d29227",
        "dbdc8b5dbdc2c4c2681c09304e6513a614d789aed5f7fa9837e945fd36f38b03",
        "c53e656ee4a4888ac2e178247a9eb20b832689b4525f6dea0faf87176f06f8ab",
    ),
    "reduce": (
        "6b0f4cb190b6258f0dc21bc6d8f9c411529d95a245c72f6e5506a4037c163072",
        "41a6d8834327f70417e931955310525484ce2ee88df9de316ea60e1b1c208c39",
        "3c3a4504b4cbfbdce507448515a5aba1e5c90955d52ae43c73ba1831dfa232e7",
        "3c68d9be6aeff16fc16f93b95402b21aa526c26dc0edc204de68eb1f341f37a6",
        "ac2010b51cf7c1747d1c66a8845160641f2a82231d275a0a68affa605a6ecdfa",
    ),
}
BASES = (0x111000040, 0x222000080, 0x3330000c0, 0x444000100)
ROLES = dict(OWNERS, l2_mov_2d_cfg=(5, 6, 7))
SCALARS = dict(SCALAR, xor=xor)
BRANCH = dict(BRANCHES, ble=lambda a, b: not BRANCHES["bgt"](a, b))
FRAME = {"product": 96, "reduce": 1920}
DMA = {0x74000000: "l_gm2lm", 0x78000000: "s_lm2gm"}
FP = {"div_s": 0x3c000000, "mul_s": 0x04000002, "svmul_s": 0x0c000000, "vvadd_s": 0x0c000002}
U32 = Struct("<I")


def digest(data):
    return sha256(data).hexdigest()


def linked(directory, name):
    source, *pins = PINS[name]
    require(digest(Path(__file__).with_name(f"{name}_fold.xpu").read_bytes()) == source, "fold MAC source identity")
    directory = Path(directory)
    first, second = directory / "a", directory / "b"
    require(not first.samefile(second), "fold MAC dual build paths")
    payloads = []
    for side in (first, second):
        raw, elf, ir, asm = ((side / f"{name}.{ext}").read_bytes() for ext in ("bin", "elf", "ll", "asm"))
        banner = f"/out/{side.name}/{name}.elf:".encode()
        require(asm.count(banner) == 1, "fold MAC assembler banner")
        asm = asm.replace(banner, f"/out/a/{name}.elf:".encode())
        files = (raw, elf, ir, asm)
        require([digest(data) for data in files] == pins, "fold MAC build identity")
        require(b'"unsafe-fp-math"="false"' in ir and b" fadd fast " not in ir and b"@llvm.fmuladd" not in ir,
                "fold MAC floating arithmetic settings")
        payloads.append(files)
    require(payloads[0] == payloads[1], "fold MAC independent outputs differ")
    raw, elf, _, listing = payloads[0]
    listing = listing.decode("ascii")
    identity = admit_linked(elf, listing, image=raw, engine="sdnn" if name == "product" else "cl")
    code = {}
    ordinary = {"load_param", "core_id", "lw_lm", "sw_lm", "rset", "ret", "j"}
    allowed = (KNOWN if name == "product" else ordinary | set(DMA.values()) | FP.keys() | {"cfg_haddr", "mfence"})
    for pc, row in decode(raw, listing, section="KERNEL").items():
        op = row["op"]
        require(op in allowed | SCALARS.keys() | BRANCH.keys(), f"unreviewed fold MAC opcode {op}")
        word = int.from_bytes(bytes.fromhex(row["bytes"]), "little")
        require(MAC_OPCODE.get(word & MAC_MASK) == (op if op in MAC_OPCODE.values() else None), "fold MAC raw engine class")
        fields = row["operands"].partition("<")[0].strip()
        args = tuple(value.strip() for value in fields.split(",")) if fields else ()
        if op in MAC_OPCODE.values():
            mode = (word & SELECTOR_MASK) >> 6
            require(mode == int(args[-1]) and mode in ((16,) if op == "mm" else (0, 1, 2)), "fold MAC selector")
        if op in FP:
            require(word & 0xfc0007ff == FP[op], f"fold reducer raw {op} word")
        if op in DMA.values():
            require(DMA[word & 0xfc000000] == op, "fold reducer raw DMA class")
        if op == "cfg_haddr":
            require(word & 0xfc00003f == 0xfc000006, "fold reducer raw DMA aperture opcode")
        if op == "mfence":
            require(word == 0xfc000002, "fold reducer raw DMA fence opcode")
        code[pc] = op, args
    require(code[0] == ("j", ("4",)) and code[12] == ("addi", ("sp", "sp", str(-FRAME[name]))), "fold MAC frame")
    for pc, (op, args) in code.items():
        if op in BRANCH.keys() | {"j"}:
            require(pc + int(args[-1]) in code and pc + int(args[-1]) >= 4, "fold MAC branch outside kernel")
    return raw, identity, code, FRAME[name]


def timeline(n, bases, cluster, lane):
    a, w, y = bases
    first, width, k = cluster * 64, 3 * n, DEPTH
    if first >= width:
        return
    tiles = (width - first + 255) // 256

    def dma_2d(port, address, lines, lm):
        yield 5 + port, "l2_mov_cfg", ((576, 832)[port], (address >> 32) | 64, 0, 0)
        yield 5 + port, "l2_mov_2d_cfg", (k, 3 * k, lines, 0)
        yield 5 + port, "l2_mov", (lm, address & MASK, k, 4)

    def shuffle(port, input_offset, output_offset, memory):
        yield from ds_config(port, k, 0)
        for bank in (0, 1):
            yield port, "shuffle_batch", (k, input_offset + bank * 16 * k, output_offset + bank, memory)

    if lane == 0:
        for fold in range(3):
            yield from dma_2d(0, a + fold * k, 3, 0)
            yield from dma_read(5, a + 9 * k, 23 * k, 3 * k, 64, 64)
            yield 5, "l2_mov", (26 * k, (a + 9 * k) & MASK, 6 * k, 0)
            yield from shuffle(0, 0, fold * 65536, 1)
    for phase in range(3 * tiles + 5):
        yield "sync", ()
        tile = phase - LANE_DELAY[lane]
        if not 0 <= tile < 3 * tiles:
            continue
        fold, offset = divmod(tile, tiles)
        col, slot = first + offset * 256, tile % 2
        require(col + 64 <= width, "fold MAC tile exceeds output width")
        local_weight, product, out = slot * 131072, slot * 8192, slot * 4096
        if lane < 2:
            fetch = w + ((col + lane * 32) * 3 + fold) * k
            require(fetch + (31 * 3 + 1) * k <= w + width * 3 * k, "fold MAC weight DMA extent")
            yield from dma_2d(lane, fetch, 32, slot * 65536)
        elif lane < 4:
            port = lane - 2
            yield from shuffle(port, slot * 65536, local_weight + port * 65536, 2)
        elif lane == 4:
            for args in ((0, 1, 0, 2), (0, ONE, 0, 1), (3, k, 3, 0)):
                yield 2, "mm_cfg", args
            for row in (0, 1):
                yield 2, "mm", (product + row * 384, fold * 65536, local_weight + row * 65536, 16)
        elif lane == 5:
            for value, selector in ((0, 10), (0, 0), (16, 1), (12, 2)):
                yield 3, "ew_cfg", (value, 0, 0, selector)
            yield 3, "ewcoeff_cfg", (ONE, 0, 0, 0)
            yield 3, "dsmadd", (out, product, product, 0)
        elif lane == 6:
            yield 4, "rs_cfg", (0, 1, 4, 1)
            yield 4, "rs_cfg", (0, 3, 0, 3)
            for bank in range(4):
                yield 4, "rs_row", (16, out + bank * 192, out + bank * 64, 16)
        else:
            target = y + (3 * fold * width + col) * 4
            yield 7, "l2_mov_cfg", (target >> 32, 256, 0, 0)
            yield 7, "l2_mov_2d_cfg", (width * 4, 256, 3, 0)
            yield 7, "l2_mov", (target & MASK, out, 256, 4)
    yield "sync", ()


def check_product(code, frame, n):
    product_spans((n,))
    totals = Counter()
    for cluster in range(4):
        for lane in range(8):
            actual = walk(code, frame, (n,), BASES[:3], cluster, lane, scalar=SCALARS, branch=BRANCH, engines=ROLES)
            expected = tuple(timeline(n, BASES[:3], cluster, lane))
            require(len(actual) == len(expected), f"fold MAC events at cluster {cluster}, lane {lane}")
            for index, (got, want) in enumerate(zip(actual, expected, strict=True)):
                require(got == want, f"fold MAC cluster {cluster}, lane {lane}, event {index}: {got} != {want}")
                totals[got[1] if len(got) == 3 else got[0]] += 1
    require(totals["mm"] == 9 * n // 32, "fold MAC compact tile coverage")
    return dict(totals)


def real(word):
    return F32.unpack(U32.pack(word))[0]


def bits(value):
    return U32.unpack(F32.pack(value))[0]


def replay_reduce(code, frame, shape, bases, cluster, lane, inputs, output, *, clusters=4, cores=16):
    args = (cluster, clusters, cores, *(word for base in bases for word in (base & MASK, base >> 32)), *shape)
    registers, lm, events = {"zero": 0}, {}, []
    pc, high, pending = 0, None, False

    def val(text):
        return registers[text] if text[0].isalpha() else int(text, 0)

    def set_reg(target, value):
        if target != "zero":
            registers[target] = value & MASK

    def addr(text):
        offset, reg = text.removesuffix(")").split("(")
        return (int(offset, 0) + val(reg)) & MASK

    def checked(address, size):
        alignment = size if size in (4, 32) else 64
        require(not pending and STACK_TOP - frame <= address < address + size <= STACK_TOP
                and address % alignment == 0, "fold reducer LM extent or fence")
        return address

    for _ in range(350000):
        op, fields = code[pc]
        following = pc + 4
        if op == "ret":
            require(not pending and registers["sp"] == STACK_TOP, "fold reducer return before retirement")
            return events
        if op in BRANCH:
            if BRANCH[op](val(fields[0]), val(fields[1])):
                following = pc + val(fields[2])
        elif op == "j":
            following = pc + val(fields[0])
        elif op == "load_param":
            set_reg(fields[0], args[val(fields[1])])
        elif op == "core_id":
            set_reg(fields[0], lane)
        elif op == "lw_lm":
            set_reg(fields[0], lm[checked(addr(fields[1]), 4)])
        elif op == "sw_lm":
            lm[checked(addr(fields[1]), 4)] = val(fields[0])
        elif op == "cfg_haddr":
            require(not pending, "fold reducer aperture change before DMA fence")
            high = val(fields[0])
        elif op in DMA.values():
            size, local, low = val(fields[0]), val(fields[1]), addr(fields[2])
            require(high is not None and 0 <= high < 16 and size > 0 and size % 64 == low % 64 == 0
                    and low + size <= 1 << 32, "fold reducer GM transfer range")
            checked(local, size)
            gm = high << 32 | low
            if op == "l_gm2lm":
                valid = [(gm - base, data) for base, data in zip(bases[:3], inputs, strict=True)
                         if 0 <= gm - base <= len(data) - size]
                require(len(valid) == 1, "fold reducer read outside typed GM inputs")
                start, data = valid[0]
                for i in range(0, size, 4):
                    lm[local + i] = U32.unpack_from(data, start + i)[0]
            else:
                start = gm - bases[3]
                require(0 <= start <= shape[0] * 4 - size and start not in output, "fold reducer output span or duplicate")
                output[start] = b"".join(U32.pack(lm[local + i]) for i in range(0, size, 4))
            events.append((op, gm, size))
            pending = True
        elif op == "mfence":
            require(pending, "fold reducer unexpected DMA fence")
            pending = False
        elif op in ("mul_s", "div_s"):
            compute = mul if op == "mul_s" else truediv
            set_reg(fields[0], bits(compute(real(val(fields[1])), real(val(fields[2])))))
        elif op in ("svmul_s", "vvadd_s"):
            dst, left, right = map(val, fields)
            checked(dst, 32)
            checked(right, 32)
            if op == "vvadd_s":
                checked(left, 32)
                words = [bits(real(lm[left + i]) + real(lm[right + i])) for i in range(0, 32, 4)]
            else:
                words = [bits(real(left) * real(lm[right + i])) for i in range(0, 32, 4)]
            for i, word in enumerate(words):
                lm[dst + i * 4] = word
        elif op == "rset":
            require(pc == 4 and fields == ("zero",), "fold reducer register reset")
        elif op == "andi" and fields[0] == "zero" and fields[2] == "0":
            pass
        else:
            set_reg(fields[0], SCALARS[op](val(fields[1]), val(fields[2])))
        pc = following
    raise ValueError("fold reducer scalar replay exceeded its bound")


def check_reduce(code, frame, n, terms):
    shape = n, terms
    reduce_spans(shape)
    values = b"".join(F32.pack(((i * 33991) % (1 << 26)) - (1 << 25) + (i % 11) / 256)
                      for i in range(27 * n))
    a = b"".join(F32.pack(x) * 16 for x in (15.125, 1.75, 0.01171875))
    w = b"".join(F32.pack(x) * 16 for x in (19.0, 2.47, 0.0625))
    inputs = values, a, w
    output = {}
    tile = min(64, (n + 1023) // 1024 * 16)
    for cluster in range(4):
        for lane in range(16):
            expected = []
            for first in range((cluster * 16 + lane) * tile, n, 64 * tile):
                size = min(tile, n - first) * 4
                if not expected:
                    expected.extend((("l_gm2lm", BASES[1], 192), ("l_gm2lm", BASES[2], 192)))
                for fold in range(3):
                    for left, right in TERMS[:terms]:
                        start = (((fold * 3 + left) * 3 + right) * n + first) * 4
                        expected.append(("l_gm2lm", BASES[0] + start, size))
                expected.append(("s_lm2gm", BASES[3] + first * 4, size))
            actual = replay_reduce(code, frame, shape, BASES, cluster, lane, inputs, output)
            require(actual == expected, f"fold reduction DMA at cluster {cluster}, lane {lane}")
    raw = b"".join(output[offset] for offset in sorted(output))
    require(raw == reference(n, terms, *inputs), "fold reduction differed from original FP32 order")
    return digest(raw)


def check_rejections(product, pf, reduce, rf):
    cases = 0
    for n in (0, 32, 65, 14592):
        require(not walk(product, pf, (n,), BASES[:3], 0, 0, scalar=SCALARS, branch=BRANCH, engines=ROLES),
                "fold product issued a command for invalid width")
        require(not replay_reduce(reduce, rf, (n, 9), BASES, 0, 0, (), {}), "fold reducer issued an invalid-width DMA")
        cases += 2
    for bases, clusters, cores in ((BASES, 3, 8), (BASES, 4, 1),
                                   ((BASES[0] + 4, *BASES[1:]), 4, 8),
                                   ((*BASES[:2], 0x3ffffffc0, BASES[3]), 4, 8)):
        require(not walk(product, pf, (64,), bases[:3], 0, 0, clusters=clusters, cores=cores,
                         scalar=SCALARS, branch=BRANCH, engines=ROLES), "fold product invalid input issued commands")
        cases += 1
    for shape, bases, clusters, cores in (((64, 7), BASES, 4, 16), ((64, 9), BASES, 4, 8),
                                          ((64, 9), (*BASES[:3], 0x4ffffffc0), 4, 16),
                                          ((64, 9), (0, *BASES[1:]), 4, 16)):
        require(not replay_reduce(reduce, rf, shape, bases, 0, 0, (), {}, clusters=clusters, cores=cores),
                "fold reducer invalid input issued a DMA")
        cases += 1
    return cases


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--max", action="store_true")
    args = parser.parse_args()
    _, pi, product, pf = linked(args.build, "product")
    _, ri, reduce, rf = linked(args.build, "reduce")
    shapes = (64, 128, 1024) + ((14528,) if args.max else ())
    reduce_shapes = ((64, 6), (128, 9), (1024, 9), (2176, 9)) + (((14528, 9),) if args.max else ())
    result = dict(product=asdict(pi), reduce=asdict(ri),
                  product_runs=[dict(n=n, commands=check_product(product, pf, n)) for n in shapes],
                  reduce_runs=[dict(n=n, terms=t, output_sha256=check_reduce(reduce, rf, n, t))
                               for n, t in reduce_shapes],
                  rejected=check_rejections(product, pf, reduce, rf))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
