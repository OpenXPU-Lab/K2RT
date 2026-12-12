# SPDX-License-Identifier: Apache-2.0
"""Byte admission and command-level replay of the two linked KL1 MAC14 entries."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from struct import pack_into

from compiler.v04.mac14 import PART, ROWS, TILE, count_parts, finish_spans, product_spans
from tensor.kl1_attention12.proof import DMA, INTEGER
from tensor.kl1_flow9.proof import BRANCH, ENGINES, MAC_MASK, MAC_OPCODE, SELECTOR_MASK, signed
from tensor.kl1_isa8.admission import admit_linked, decode, require
from tensor.kl1_attention12.contract import F32, U32


PINS = {
    "product": {
        "xpu": "306524a16a9195769111ead8e33ada4e41cd239790460620a1db97d2e7a74b94",
        "bin": "cbec7a7cb6f47d07b85a594f4ab83fac2adb9e84b2f48290f566fb119801dfa1",
        "elf": "0324821623bc6c5d7e1004c43d90c41730b1a6e5078bf97a23c33717dd3dca8f",
        "ll": "c298ae0bf20f87a4cf653c2af5245333d6c876ca330cfef370cc67b18cac2aed",
        "asm": "76aa0025cf413add68c37568fa84e0281c3ec37e53cc16780d380c7e0b51f366",
    },
    "finish": {
        "xpu": "b51f657f52e5ab5d1ced974f6a195e000520c05cc6e6b86e8f886bc50388c7fe",
        "bin": "01780fba887c547a89c1dcf87ca308d20b2176835ab1a7cc5b74f5207887c8c9",
        "elf": "e11728f6dea166b171254ab6111d30fee3f2667c4767c845f541312779d2ced3",
        "ll": "a4ef76722d923037473ec54d4f2f6f052955ee4e7782ee45ce44956c49870789",
        "asm": "5dbd4527d1a54c74261be0a70cfcd89113688fa8340da3518306a145972d3a6d",
    },
}
SCALAR = dict(INTEGER, muli=lambda a, b: a * b, div=lambda a, b: signed(a) // signed(b),
              min=lambda a, b: min(signed(a), signed(b)))
BRANCHES = dict(BRANCH, bge=lambda a, b: signed(a) >= signed(b))
OWNERS = dict(ENGINES, l2_mov_2d_cfg=(5, 7))
GM = {*DMA.values(), "cfg_haddr", "mfence"}
CAST = {"float2fix": 3, "fix2float": 4}
CONTROL = {"ret", "j", "load_param", "core_id", "rset", "lw_lm", "sw_lm"}
BASES = (0x111000040, 0x222000080, 0x3330000c0)
FRAME = {"product": 128, "finish": 256}
MASK, ONE, SP = 0xffffffff, 0x3f800000, 16256


def digest(payload):
    return sha256(payload).hexdigest()


def instructions(raw, listing, name):
    code = {}
    ops = OWNERS.keys() | {"lock", "xfence", "unlock"} if name == "product" else GM | CAST.keys()
    for pc, row in decode(raw, listing, section="KERNEL").items():
        op = row["op"]
        word = int.from_bytes(bytes.fromhex(row["bytes"]), "little")
        require(op in CONTROL | SCALAR.keys() | BRANCHES.keys() | ops, f"unreviewed MAC14 op at {pc:#x}: {op}")
        require(MAC_OPCODE.get(word & MAC_MASK) == (op if op in MAC_OPCODE.values() else None),
                "MAC14 machine class differs from trusted listing")
        args = row["operands"].partition("<")[0].strip()
        code[pc] = op, tuple(value.strip() for value in args.split(",")) if args else ()
        if op in ("mm", "mm_cfg"):
            selector = (word & SELECTOR_MASK) >> 6
            require(selector == int(code[pc][1][-1]) and selector in ((16,) if op == "mm" else (0, 1, 2)),
                    "MAC14 machine selector")
        if op in CAST:
            require(word & 0xfc0007ff == 0x04000000 | CAST[op], "MAC14 requires signed scalar conversion")
        if op in DMA.values():
            require(DMA[word & 0xfc000000] == op, "MAC14 CL DMA opcode")
    require(code[0] == ("j", ("4",)) and code[12] == ("addi", ("sp", "sp", str(-FRAME[name]))),
            "MAC14 entry or stack frame")
    for pc, (op, args) in code.items():
        if op in (BRANCHES.keys() | {"j"}):
            require(pc + int(args[-1]) in code and pc + int(args[-1]) >= 4, "MAC14 branch leaves KERNEL")
    return code


def _load(directory, name):
    source = Path(__file__).with_name(name + ".xpu").read_bytes()
    require(digest(source) == PINS[name]["xpu"], "MAC14 source identity")
    first, second = directory / "a", directory / "b"
    require(not first.samefile(second), "MAC14 requires two independent outputs")
    files = []
    for side in (first, second):
        payload = {}
        for ext in ("elf", "bin", "asm", "ll"):
            raw = (side / f"{name}.{ext}").read_bytes()
            if ext == "asm":
                src = f"/out/{side.name}/{name}.elf:".encode()
                require(raw.count(src) == 1, "MAC14 listing identity")
                raw = raw.replace(src, f"/out/a/{name}.elf:".encode())
            require(digest(raw) == PINS[name][ext], f"MAC14 {side.name}/{name}.{ext} identity")
            payload[ext] = raw
        files.append(payload)
    require(files[0] == files[1], "MAC14 A/B outputs differ")
    payload = files[0]
    raw, listing = payload["bin"], payload["asm"].decode("ascii")
    identity = admit_linked(payload["elf"], listing, image=raw, engine="cl" if name == "finish" else "sdnn")
    return raw, identity, instructions(raw, listing, name)


def linked(directory):
    return tuple(_load(Path(directory), name)[:2] for name in ("product", "finish"))


def simulate(name, code, shape, bases, cluster, lane=0, *, clusters=4, cores=None, words=None):
    if cores is None:
        cores = 1 if name == "product" else 16
    params = (cluster, clusters, cores, *(word for base in bases for word in (base & MASK, base >> 32)), *shape)
    reg, lm, observed, outputs = {"zero": 0}, {}, [], {}
    pc, engine, fenced, high, pending = 0, None, False, None, None

    def value(arg):
        return reg[arg] if arg[0].isalpha() else int(arg, 0)

    def put(arg, val):
        if arg != "zero":
            reg[arg] = val & MASK

    def pointer(arg):
        offset, base = arg.removesuffix(")").split("(")
        return (int(offset, 0) + value(base)) & MASK

    def local(arg):
        address = pointer(arg)
        require(SP - FRAME[name] <= address < SP and address % 4 == 0, "MAC14 scalar LM extent")
        require(pending is None or not pending <= address < pending + 64, "MAC14 LM before DMA fence")
        return address

    for _ in range(2_500_000):
        op, args = code[pc]
        after = pc + 4
        if op == "ret":
            require(engine is None and pending is None and reg.get("sp") == SP, "MAC14 return before retirement")
            return observed, outputs
        if op in BRANCHES:
            if BRANCHES[op](value(args[0]), value(args[1])):
                after = pc + value(args[2])
        elif op == "j":
            after = pc + value(args[0])
        elif op == "load_param":
            put(args[0], params[value(args[1])])
        elif op == "core_id":
            put(args[0], lane)
        elif op == "lw_lm":
            put(args[0], lm[local(args[1])])
        elif op == "sw_lm":
            lm[local(args[1])] = value(args[0])
        elif op == "lock":
            require(engine is None, "MAC14 nested engine locks")
            engine, fenced = value(args[1]), False
        elif op == "xfence":
            require(engine is not None, "MAC14 fence without an engine lock")
            fenced = True
        elif op == "unlock":
            require(engine == value(args[1]) and fenced, "MAC14 unlock before fence")
            engine = None
        elif op in OWNERS:
            require(engine in OWNERS[op], f"MAC14 wrong engine lock for {op}")
            observed.append((engine, op, tuple(map(value, args))))
            fenced = False
        elif op == "cfg_haddr":
            require(pending is None, "MAC14 CL aperture changed with DMA pending")
            high = value(args[0])
        elif op in DMA.values():
            length, scratch, low = value(args[0]), value(args[1]), pointer(args[2])
            require(pending is None and high is not None and 0 <= high < 16 and length == 64
                    and scratch % 64 == low % 64 == 0 and low + length <= 1 << 32
                    and SP - FRAME[name] <= scratch <= SP - 64, "MAC14 CL DMA bounds or fence")
            gm = high << 32 | low
            n, count = shape
            pitch = ROWS * n * 4
            if op == "l_gm2lm":
                offset = gm - bases[0]
                require(0 <= offset <= count * pitch - length, "MAC14 join input extent")
                for j in range(0, 64, 4):
                    lm[scratch + j] = words((offset + j) // 4)
            else:
                offset = gm - bases[1]
                require(0 <= offset <= pitch - length and offset not in outputs, "MAC14 join output extent or alias")
                outputs[offset] = tuple(lm[scratch + j] for j in range(0, 64, 4))
            observed.append((op, gm, length))
            pending = scratch
        elif op == "mfence":
            require(pending is not None, "MAC14 CL fence without DMA")
            pending = None
        elif op == "float2fix":
            exact = F32.unpack(U32.pack(value(args[1])))[0]
            require(abs(exact) <= 1 << 24 and exact == int(exact), "MAC14 join received an inexact partial")
            put(args[0], int(exact))
        elif op == "fix2float":
            put(args[0], U32.unpack(F32.pack(signed(value(args[1]))))[0])
        elif op == "rset":
            require(pc == 4 and args == ("zero",), "MAC14 unexpected register reset")
        elif op == "andi" and args[0] == "zero" and args[2] == "0":
            pass
        else:
            put(args[0], SCALAR[op](value(args[1]), value(args[2])))
        pc = after
    raise ValueError("MAC14 scalar command replay exceeded its step bound")


def expected_product(n, k, bases, cluster):
    a, w, y = bases
    rows, slot, pitch = ROWS, TILE * PART, ROWS * n * 4
    parts = count_parts(k)
    count = n // TILE
    commands = []

    def emit(owner, op, *args):
        commands.append((owner, op, args))

    def dma_in(address, length, extent_base, extent):
        require(address % 64 == length % 64 == 0 and extent_base <= address
                and address + (TILE - 1) * k + length <= extent_base + extent,
                "MAC14 product input rectangle")
        emit(5, "l2_mov_cfg", 512 | 64, (address >> 32) | 64, 0, 0)
        emit(5, "l2_mov_2d_cfg", length, k, TILE, 0)
        emit(5, "l2_mov", 0, address & MASK, length, 4)

    def ds(length, address, memory):
        emit(0, "ds_cfg", 0, 0, 0, 0)
        emit(0, "ds_cfg", length, 0, 0, 1)
        emit(0, "ds_cfg", 16, 0, 0, 11)
        emit(0, "shuffle_batch", length, 0, address, memory)
        emit(0, "shuffle_batch", length, 16 * length, address + 1, memory)

    def store(address, two_parts):
        require(y <= address and (address - y) % 128 == 0 and
                address + (rows - 1) * n * 4 + 128 <= y + pitch * (parts if parts > 2 else 1),
                "MAC14 product output rectangle")
        emit(3, "ew_cfg", 0, 0, 0, 10)
        emit(3, "ew_cfg", 0, 0, 0, 0)
        emit(3, "ew_cfg", 16, 0, 0, 1)
        emit(3, "ew_cfg", 2 * rows, 0, 0, 2)
        emit(3, "ewcoeff_cfg", ONE, ONE if two_parts else 0, 0, 0)
        emit(3, "dsmadd", 0, 0, rows * 128 if two_parts else 0, 0)
        emit(4, "rs_cfg", 0, 1, 2, 1)
        emit(4, "rs_cfg", 0, rows, 0, 3)
        emit(4, "rs_row", 16, 0, 0, 16)
        emit(4, "rs_row", 16, rows * 64, 64, 16)
        emit(7, "l2_mov_cfg", address >> 32, 256, 0, 0)
        emit(7, "l2_mov_2d_cfg", n * 4, 128, rows, 0)
        emit(7, "l2_mov", address & MASK, 0, 128, 4)

    if cluster >= count:
        return commands
    for i in range(parts):
        length = min(PART, k - i * PART)
        dma_in(a + i * PART, length, a, TILE * k)
        ds(length, slot * i, 1)
    for tile in range(cluster, count, 4):
        col = tile * TILE
        for i in range(parts):
            length = min(PART, k - i * PART)
            dma_in(w + col * k + i * PART, length, w, n * k)
            ds(length, 0, 2)
            emit(2, "mm_cfg", 0, 1, 0, 2)
            emit(2, "mm_cfg", 0, ONE, 0, 1)
            emit(2, "mm_cfg", rows, length, rows, 0)
            emit(2, "mm", 0 if parts > 2 else i * rows * 128, slot * i, 0, 16)
            if parts > 2:
                store(y + i * pitch + col * 4, False)
        if parts <= 2:
            store(y + col * 4, parts == 2)
    return commands


def check_product(code, n, k):
    product_spans((n, k))
    totals = Counter()
    for cluster in range(4):
        actual, _ = simulate("product", code, (n, k), BASES, cluster)
        expected = expected_product(n, k, BASES, cluster)
        require(len(actual) == len(expected), "MAC14 product event count differs")
        for index, (a, b) in enumerate(zip(actual, expected, strict=True)):
            require(a == b, f"MAC14 product cluster {cluster}, event {index}: {a} != {b}")
        totals.update(op for _, op, _ in actual)
    return dict(totals)


def check_finish(code, n, count):
    finish_spans((n, count))
    pitch = ROWS * n

    def operand(index):
        part, lane = divmod(index, pitch)
        magnitude = (1 << 24) - ((lane + part * 29) & 255)
        return magnitude if (lane + part) % 3 else -magnitude

    def words(index):
        return U32.unpack(F32.pack(operand(index)))[0]

    output = bytearray(pitch * 4)
    writes = set()
    for cluster in range(4):
        for lane in range(16):
            events, tiles = simulate("finish", code, (n, count), BASES[:2], cluster, lane, words=words)
            expected = []
            for first in range((lane * 4 + cluster) * 16, pitch, 64 * 16):
                expected.extend(("l_gm2lm", BASES[0] + (first + part * pitch) * 4, 64) for part in range(count))
                expected.append(("s_lm2gm", BASES[1] + first * 4, 64))
            require(events == expected and writes.isdisjoint(tiles), "MAC14 join DMA schedule or coverage")
            writes.update(tiles)
            for offset, values in tiles.items():
                pack_into("<16I", output, offset, *values)
    require(len(writes) == pitch // 16, "MAC14 join result coverage")
    gold = b"".join(F32.pack(sum(operand(i + part * pitch) for part in range(count))) for i in range(pitch))
    require(output == gold, "MAC14 integer join differs from exact reference")
    return digest(output)


def check_rejections(product, finish):
    rejected = 0
    for name, code, nominal, bases, cores, bad_shapes in (
        ("product", product, (96, 2048), BASES, 1, ((0, 2048), (33, 2048), (131104, 2048),
                                                    (96, 32), (96, 2050), (96, 6208))),
        ("finish", finish, (96, 6), BASES[:2], 16, ((0, 6), (33, 6), (131104, 6),
                                                   (96, 2), (96, 7))),
    ):
        launches = [(shape, bases, 0, 4, cores) for shape in bad_shapes]
        launches.extend(((nominal, bases, 0, 1, cores), (nominal, bases, 0, 4, 8),
                         (nominal, (bases[0] + 4, *bases[1:]), 0, 4, cores),
                         (nominal, (*bases[:-1], 0x3ffffffc0), 0, 4, cores),
                         (nominal, (*bases[:-1], 0x1030000100), 0, 4, cores)))
        if name == "product":
            launches.append((nominal, bases, 1, 4, cores))
        for shape, pointers, lane, clusters, count in launches:
            seen, _ = simulate(name, code, shape, pointers, 0, lane, clusters=clusters, cores=count,
                               words=lambda _: 0)
            require(not seen, f"invalid MAC14 {name} request issued device commands")
            rejected += 1
    return rejected


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path)
    cli.add_argument("--max", action="store_true", help="also replay the longest product schedules")
    args = cli.parse_args()
    _, product, pm = _load(args.build, "product")
    _, finish, fm = _load(args.build, "finish")
    probes = [(32, 64), (96, 1024), (160, 1088), (384, 2048), (96, 2112), (128, 6144)]
    if args.max:
        probes.extend(((97920, 2048), (97920, 6144), (131072, 6144)))
    results = [dict(shape=shape, **check_product(pm, *shape)) for shape in probes]
    merged = [dict(shape=shape, output_sha256=check_finish(fm, *shape)) for shape in ((32, 3), (96, 6), (512, 6))]
    print(json.dumps(dict(product=asdict(product), finish=asdict(finish), product_runs=results, finish_runs=merged,
                          rejected=check_rejections(pm, fm)), indent=2))


if __name__ == "__main__":
    main()
