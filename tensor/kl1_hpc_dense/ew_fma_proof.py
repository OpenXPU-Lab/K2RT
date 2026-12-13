# SPDX-License-Identifier: Apache-2.0
"""Replay the linked two-step and vector-coefficient rounding programs."""

from argparse import ArgumentParser
import json
from pathlib import Path

from tensor.kl1_flow9.proof import MASK, ONE, dma_read, ds_config, walk
from tensor.kl1_isa8.admission import admit_linked, decode, require
from tensor.kl1_stream16.proof import BASES, BRANCHES, PRODUCT_KNOWN, SCALAR

from .ew_fma import ROWS, digest, fixture, references


POINTERS = BASES[:3]
FORMATS = ("bin", "elf", "ll", "asm")


def linked(directory, image_pin):
    a, b = directory / "a", directory / "b"
    require(a.is_dir() and b.is_dir() and not a.samefile(b), "EW rounding independent builds")
    require(all(not (a / f"probe.{ext}").samefile(b / f"probe.{ext}") for ext in FORMATS), "EW rounding shared artifact")
    output = []
    for side in (a, b):
        data = {ext: (side / f"probe.{ext}").read_bytes() for ext in FORMATS}
        banner = f"/out/{side.name}/probe.elf:".encode()
        require(data["asm"].count(banner) == 1, "EW rounding decoder banner")
        data["asm"] = data["asm"].replace(banner, b"/out/a/probe.elf:")
        output.append(data)
    a, b = output
    require(a == b and digest(a["bin"]) == image_pin, "EW rounding linked pins")
    disassembly = a["asm"].decode("ascii")
    admit_linked(a["elf"], disassembly, image=a["bin"], engine="sdnn")
    code = {}
    for pc, insn in decode(a["bin"], disassembly, section="KERNEL").items():
        op = insn["op"]
        args = insn["operands"].partition("<")[0].strip()
        fields = tuple(arg.strip() for arg in args.split(",")) if args else ()
        require(op in PRODUCT_KNOWN and op not in {"mm", "mm_cfg", "l_gm2lm", "mfence", "cfg_haddr", "sync"},
                f"EW rounding opcode {pc:#x} {op}")
        code[pc] = op, fields
    frame = -min((int(args[2], 0) for op, args in code.values() if op == "addi" and args[:2] == ("sp", "sp")), default=0)
    require(0 <= frame <= 512 and frame % 64 == 0, "EW rounding scalar stack extent")
    for pc, (op, args) in code.items():
        if op in BRANCHES or op == "j":
            target = pc + int(args[-1], 0)
            require(target >= 4 and target in code, "EW rounding branch leaves KERNEL")
    return code, frame, {ext: digest(raw) for ext, raw in a.items()}


def expected(rows, direct):
    src, scale, out = POINTERS
    size = rows * 64
    yield from dma_read(5, src, size*2, 0, 0, 0)
    yield from dma_read(5, scale, size, 16384, 0, 0)
    yield from ds_config(0, 32, 2)
    for row in range(rows):
        for base in (0, size, 16384):
            index = base + row * 64
            yield 0, "shuffle_coa", (1, index, index, 4)
    for value, selector in ((0, 10), (0, 0), (16, 1), (rows, 2)):
        yield 3, "ew_cfg", (value, 0, 0, selector)
    if direct:
        yield 3, "ewcoeff_cfg", (ONE, 16384, 0, 2)
        yield 3, "dsmadd", (0, size, 0, 0)
    else:
        yield 3, "ewcoeff_cfg", (0, 0, ONE, 0)
        yield 3, "dsmul", (32768, 0, 16384, 1)
        yield 3, "ewcoeff_cfg", (ONE, ONE, 0, 0)
        yield 3, "dsmadd", (0, size, 32768, 0)
    yield 4, "rs_cfg", (0, 1, 1, 1)
    yield 4, "rs_cfg", (0, rows, 0, 3)
    yield 4, "rs_row", (16, 0, 0, 16)
    yield 7, "l2_mov_cfg", (out >> 32, 256, 0, 0)
    yield 7, "l2_mov", (out & MASK, 0, size, 0)


def admit(directory, image_pin):
    code, frame, pins = linked(directory, image_pin)
    cases = []
    for rows in ROWS:
        data = fixture(rows)
        oracle = references(*data, rows)
        distance = sum(oracle["fused"][i:i+4] != oracle["separate"][i:i+4] for i in range(0, rows*64, 4))
        require(distance >= rows * 8, "EW rounding exact theories need distinguishable sentinels")
        for direct in (0, 1):
            moves = walk(code, frame, (rows, direct), POINTERS, 0, 0,
                         clusters=4, cores=8, scalar=SCALAR, branch=BRANCHES)
            target = list(expected(rows, direct))
            require(moves == target, f"EW rounding role sequence {rows}/{direct}: {moves[-12:]} vs {target[-12:]}")
            cases.append(dict(rows=rows, direct=direct, events=len(moves), sentinels=distance,
                              source=digest(data[0]), scales=digest(data[1]), theory={k: digest(v) for k, v in oracle.items()}))
    malformed = [(p, POINTERS, 0, 0, 4, 8) for p in ((0, 0), (16, 1), (129, 1), (128, 2), (0xffffffff, 1))]
    malformed.extend(((128, 1), POINTERS, 0, 0, c, l) for c, l in ((1, 8), (4, 1), (4, 16)))
    malformed.extend(((128, 1), POINTERS, c, l, 4, 8) for c in range(4) for l in range(8) if c or l)
    for i in range(3):
        for bad in (0, 1 << 36, 0x1ffffffc0, 0x100000041):
            malformed.append(((128, 1), (*POINTERS[:i], bad, *POINTERS[i+1:]), 0, 0, 4, 8))
    for shape, bases, cl, lane, clusters, cores in malformed:
        require(not walk(code, frame, shape, bases, cl, lane, clusters=clusters, cores=cores,
                         scalar=SCALAR, branch=BRANCHES), "EW rounding invalid launch issued a command")
    return dict(schema="k2rt.hpc.dense.ew-fma.v1", images=pins, frame=frame, instructions=len(code),
                source=digest(Path(__file__).with_name("ew_fma.xpu").read_bytes()), cases=cases, rejected=len(malformed))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("pin")
    args = parser.parse_args()
    print(json.dumps(admit(args.build, args.pin), indent=2))
