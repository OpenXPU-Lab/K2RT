#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Trace the linked Q5_K fold image with the checked scalar KL1 CL model."""

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import re
from struct import Struct
import sys

MASK = 0xFFFFFFFF
WORD = Struct("<I")
FLOAT = Struct("<f")
ENTRY = "k2rt41_q5k_fold_m1"
ROOT = Path(__file__).resolve().parent
GUARD = ROOT.parents[1] / "k2lowbits-261214/runs/iq3sr03-guard/admission.py"
OPS = frozenset("add add_s addi and andi beq bgt bne cfg_haddr core_id fix2float j l_gm2lm load_param lw_lm mfence mul mul_s muli or ori ret rset s_lm2gm seteq setgt setlt setne sll slli sra srl srli sub sub_s sw_lm xor".split())
REG = re.compile(r"r([0-9]+)$")
MEM = re.compile(r"(-?\d+)\(([a-z0-9]+)\)$")
DMA = frozenset(("l_gm2lm", "s_lm2gm"))


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def register(text):
    if text == "zero":
        return 0
    if text == "sp":
        return 29
    match = REG.fullmatch(text)
    require(match is not None and int(match[1]) < 32, f"unknown register {text}")
    return int(match[1])


def operands(row):
    op = row["op"]
    require(op in OPS, f"unmodeled instruction {op}")
    args = row["operands"].split(" <", 1)[0].split(", ") if row["operands"] else []
    if op in DMA or op in ("lw_lm", "sw_lm"):
        offset = MEM.fullmatch(args.pop())
        require(offset is not None, f"invalid memory operand at {row['pc']}")
        return (op, *map(register, args), register(offset[2]), int(offset[1]))
    if op in ("addi", "andi", "ori", "muli", "slli", "srli", "beq", "bne", "bgt"):
        return (op, *map(register, args[:2]), int(args[2]))
    if op == "j":
        return op, int(args[0])
    return (op, *map(register, args))


def signed(word):
    return word - (1 << 32) if word > 0x7FFFFFFF else word


def float_at(word):
    return FLOAT.unpack(WORD.pack(word))[0]


def iword(value):
    return WORD.unpack(FLOAT.pack(value))[0]


def trace(program, params, core, memory, expected_dma):
    registers = [0] * 32
    # This is the frame aperture pinned by the linked prologue. Mark every
    # written byte so stale LM cannot satisfy a read or output transfer.
    lm = bytearray(16256)
    initialized = bytearray(16256)
    lm_min, lm_max = len(lm), 0
    high = None
    pc = 0
    dma_pending = False
    trace_dma = []
    executed = set()
    steps = 0
    while True:
        steps += 1
        if pc not in program or steps > 4_000_000:
            raise ValueError(f"runaway trace at PC {pc:#x}")
        executed.add(pc)
        op, *args = program[pc]
        next_pc = pc + 4
        if op == "ret":
            require(not dma_pending and registers[29] == len(lm), "improper termination")
            break
        if op == "j" or op in ("beq", "bne", "bgt"):
            if op == "j":
                pc = args[0]
                continue
            a, b, offset = args
            taken = (registers[a] == registers[b] if op == "beq" else
                     registers[a] != registers[b] if op == "bne" else signed(registers[a]) > signed(registers[b]))
            if taken:
                next_pc = pc + offset
        elif op == "lw_lm" or op == "sw_lm":
            data, base, offset = args
            loc = registers[base] + offset
            if not 4864 <= loc <= len(lm) - 4 or loc & 3 or dma_pending:
                raise ValueError(f"invalid LM word access at PC {pc:#x}, address {loc:#x}")
            lm_min, lm_max = min(lm_min, loc), max(lm_max, loc + 4)
            if op == "lw_lm":
                if initialized[loc] != 1:
                    raise ValueError(f"uninitialized LM word at PC {pc:#x}, address {loc:#x}")
                registers[data] = WORD.unpack_from(lm, loc)[0]
            else:
                WORD.pack_into(lm, loc, registers[data])
                initialized[loc:loc + 4] = b"\1" * 4
        elif op in DMA:
            count, local, global_, offset = args
            length, loc = registers[count], registers[local]
            require(high is not None, "DMA without fresh high address")
            address = (high << 32) + registers[global_] + offset
            record = (pc, op, address, loc, length)
            require(not dma_pending and len(trace_dma) < len(expected_dma), f"unexpected DMA {record}")
            require(record == expected_dma[len(trace_dma)], f"wrong DMA {record} expected {expected_dma[len(trace_dma)]}")
            require(not (address | loc | length) & 63 and length > 0 and 4864 <= loc <= len(lm) - length,
                    f"invalid DMA extent {record}")
            trace_dma.append(record)
            lm_min, lm_max = min(lm_min, loc), max(lm_max, loc + length)
            for base, region in memory.items():
                index = address - base
                if 0 <= index <= len(region) - length:
                    if op == "l_gm2lm" and isinstance(region, bytes):
                        lm[loc:loc + length] = region[index:index + length]
                        initialized[loc:loc + length] = b"\1" * length
                        break
                    if op == "s_lm2gm" and isinstance(region, bytearray):
                        require(initialized[loc:loc + length].count(1) == length, "uninitialized DMA output")
                        region[index:index + length] = lm[loc:loc + length]
                        break
            else:
                raise ValueError(f"DMA policy or region violation: {record}")
            dma_pending = True
            high = None
        elif op == "cfg_haddr":
            high = registers[args[0]]
            require(high < 16 and not dma_pending, "invalid DMA high-address register")
        elif op == "mfence":
            dma_pending = False
        elif op == "rset":
            require(pc == 4 and args == [0], "unexpected register reset")
        elif op == "load_param":
            dest, index = args
            registers[dest] = params[registers[index]]
        elif op == "core_id":
            registers[args[0]] = core
        else:
            dest, rs, *operand = args
            a = registers[rs]
            b = operand[0] if op in ("addi", "andi", "ori", "muli", "slli", "srli") else registers[operand[0]] if operand else 0
            if op == "add" or op == "addi": value = a + b
            elif op == "sub": value = a - b
            elif op == "and" or op == "andi": value = a & b
            elif op == "or" or op == "ori": value = a | b
            elif op == "xor": value = a ^ b
            elif op == "mul" or op == "muli": value = a * b
            elif op == "slli" or op == "sll": value = a << (b & 31)
            elif op == "srl" or op == "srli": value = a >> (b & 31)
            elif op == "sra": value = signed(a) >> (b & 31)
            elif op == "seteq": value = a == b
            elif op == "setne": value = a != b
            elif op == "setgt": value = signed(a) > signed(b)
            elif op == "setlt": value = signed(a) < signed(b)
            elif op == "fix2float": value = iword(signed(a))
            elif op == "mul_s": value = iword(float_at(a) * float_at(b))
            elif op == "add_s": value = iword(float_at(a) + float_at(b))
            elif op == "sub_s": value = iword(float_at(a) - float_at(b))
            else: raise ValueError(f"unmodeled arithmetic {op}")
            registers[dest] = value & MASK
        registers[0] = 0
        pc = next_pc
    require(trace_dma == expected_dma, f"missing DMA for cluster {params[0]}, core {core}")
    return steps, lm_min, lm_max, executed


def words_for(cluster, clusters, cores, addresses, k, n):
    words = [cluster, clusters, cores]
    for address in addresses:
        words.extend((address & MASK, address >> 32))
    return words + [k, n]


class RepeatedChunk(bytes):
    """Synthetic read-only GM region. Every scheduled chunk still moves into LM."""

    def __new__(cls, extent, chunk):
        return super().__new__(cls)

    def __init__(self, extent, chunk):
        self.extent = extent
        self.chunk = chunk

    def __len__(self):
        return self.extent

    def __getitem__(self, item):
        require(item.start % len(self.chunk) == 0 and item.stop - item.start == len(self.chunk), "invalid virtual chunk extent")
        return self.chunk


def expected_transfers(bases, cluster, core, n, valid_x):
    worker = core * 4 + cluster
    p, meta, x, y = bases
    if worker >= n // 32:
        return []
    schedule = [(0x1050, "l_gm2lm", x, 13696, 2560)]
    for tile in range(worker, n // 32, 64):
        if valid_x:
            schedule.append((0x1770, "l_gm2lm", meta + tile * 4096, 9600, 4096))
            schedule.extend((0x1888, "l_gm2lm", p + tile * 16384 + chunk * 4096, 5504, 4096) for chunk in range(4))
        schedule.append((0x1ec4, "s_lm2gm", y + tile * 128, 5376, 128))
    return schedule


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("ref", type=Path)
    parser.add_argument("--guard", default=GUARD, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("kl1_admission", args.guard)
    admission = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = admission
    spec.loader.exec_module(admission)
    identity = []
    listing = None
    for arm in ("a", "b"):
        prefix = args.build / arm / "fold_q5k"
        asm = prefix.with_suffix(".asm")
        image = prefix.with_suffix(".bin").read_bytes()
        proof = admission.admit_files(prefix.with_suffix(".elf"), asm, image=prefix.with_suffix(".bin"), engine="cl")
        require(len(re.findall(r"(?m)^00000004 " + ENTRY + r":$", asm.read_text())) == 1, "entry symbol not at PC 4")
        arm_listing = admission.decode(image, asm, section="KERNEL")
        require(listing is None or listing == arm_listing, "A/B instruction identity mismatch")
        listing = arm_listing
        padded = image + bytes((-len(image)) % 64)
        identity.append(dict(asdict(proof), upload_bytes=len(padded), upload_sha256=sha256(padded).hexdigest()))
    require(identity[0] == identity[1], "A/B image mismatch")
    program = {pc: operands(row) for pc, row in listing.items()}
    require(program[0] == ("j", 4) and program[4] == ("rset", 0), "invalid PC0 trampoline")
    require(program[8] == ("addi", 29, 0, 16256) and program[12] == ("addi", 29, 29, -11392), "changed frame")
    require({pc for pc, row in program.items() if row[0] in DMA} == {0x1050, 0x1770, 0x1888, 0x1ec4}, "changed DMA sites")
    float_pcs = {"add_s": (0x193c, 0x1d08, 0x1d60), "mul_s": (0x1920, 0x1928, 0x1930, 0x1d28),
                 "fix2float": (0x1924, 0x192c), "sub_s": (0x1934,)}
    for op, positions in float_pcs.items():
        require(tuple(pc for pc, row in program.items() if row[0] == op) == positions, f"changed {op} sites")
    for pc, (op, *fields) in program.items():
        if op in {"beq", "bne", "bgt"}:
            require(pc + fields[-1] in program, f"invalid branch target at {pc:#x}")

    bases = (0x180000000, 0x240000000, 0x380100000, 0x480200000)
    full = 12288
    malformed = {
        "grid-clusters": (0, 3, 16, 0, bases, 2048, full),
        "grid-cores": (0, 4, 8, 0, bases, 2048, full),
        "cluster-index": (4, 4, 16, 0, bases, 2048, full),
        "core-index": (0, 4, 16, 16, bases, 2048, full),
        "k": (0, 4, 16, 0, bases, 2047, full),
        "n": (0, 4, 16, 0, bases, 2048, full + 32),
    }
    extents = (full * 512, full * 128, 2560, full * 4)
    for i, slot in enumerate(("p", "meta", "x", "y")):
        pointers = list(bases)
        boundary = ((i + 2) << 32) - extents[i] + 256
        for mode, address in (("null", 0), ("unaligned", pointers[i] + 64), ("over-36-bit", 1 << 36),
                              ("cross-4gib", boundary)):
            pointers[i] = address
            malformed[f"{slot}-{mode}"] = (0, 4, 16, 0, tuple(pointers), 2048, full)
    names = ("p", "meta", "x", "y")
    for i in range(4):
        for j in range(i + 1, 4):
            pointers = list(bases)
            pointers[j] = pointers[i] + 256
            malformed[f"overlap-{names[i]}-{names[j]}"] = (0, 4, 16, 0, tuple(pointers), 2048, full)
    visited = set()
    for cluster, clusters, cores, core, pointers, k, n in malformed.values():
        visited |= trace(program, words_for(cluster, clusters, cores, pointers, k, n), core, {}, [])[3]

    manifest = json.loads((args.ref / "receipt.json").read_bytes())
    fixture = manifest["cases"]["l08s1-n512"]
    data = []
    for key, length in (("p", 262144), ("meta", 65536), ("x", 2560), ("y", 2048)):
        entry = fixture[key]
        contents = (args.ref / entry["file"]).read_bytes()
        require(len(contents) == length == entry["bytes"] and sha256(contents).hexdigest() == entry["sha256"], "invalid fixture identity")
        data.append(contents)
    p, meta, x, gold = data
    nan = WORD.pack(0x7fc00000)
    bad_x = x[:292] + b"\1" + x[293:]
    bad_p = FLOAT.pack(1.5) + FLOAT.pack(62993) + p[8:]
    row_head = bytes([0, 0x7c]) + bytes(126)
    edge = tuple(((i + 2) << 32) - count for i, count in enumerate(extents))
    cases = [("real-l08s1-n512", bases, p, meta, x, gold, True),
             ("bad-x-n512", bases, p, meta, bad_x, nan * 512, False),
             ("bad-k16-n512", bases, bad_p, meta, x, nan * 2 + gold[8:], True),
             ("dma-edge-n12288", edge, RepeatedChunk(extents[0], bytes(4096)),
              RepeatedChunk(extents[1], row_head * 32), x, nan * full, True)]
    result = {}
    for label, addresses, input_p, input_meta, input_x, expected, valid_x in cases:
        n = len(expected) // 4
        regions = {addresses[0]: input_p, addresses[1]: input_meta, addresses[2]: input_x,
                   addresses[3]: bytearray([0xA5]) * len(expected)}
        stats = []
        counts = Counter()
        for cluster in range(4):
            for core in range(16):
                schedule = expected_transfers(addresses, cluster, core, n, valid_x)
                steps, lo, hi, examined = trace(program, words_for(cluster, 4, 16, addresses, 2048, n), core, regions, schedule)
                counts.update(pc for pc, _, _, _, _ in schedule)
                stats.append((steps, lo, hi))
                visited |= examined
        actual = regions[addresses[3]]
        require(actual == expected, f"linked FP32 differs at {label}")
        result[label] = {"f32_words": n, "modeled_instructions": sum(item[0] for item in stats),
                         "lm_lo": min(item[1] for item in stats), "lm_hi_exclusive": max(item[2] for item in stats),
                         "workers": len(stats), "reads_x": counts[0x1050], "reads_meta": counts[0x1770],
                         "reads_p": counts[0x1888], "writes_y": counts[0x1ec4],
                         "gm_to_lm_bytes": 2560 * counts[0x1050] + 4096 * (counts[0x1770] + counts[0x1888]),
                         "lm_to_gm_bytes": 128 * counts[0x1ec4], "expected_sha256": sha256(expected).hexdigest(),
                         "actual_sha256": sha256(actual).hexdigest(), "x_sha256": sha256(input_x).hexdigest()}
        print(f"PASS linked {label} with {n} FP32 words and {sum(counts.values())} checked DMA calls", flush=True)

    report = {"arms": identity, "entry": ENTRY, "entry_pc": 4, "upload_pc": 0, "lm_frame_bytes": 11392,
              "guard_sha256": sha256(args.guard.read_bytes()).hexdigest(),
              "static_instructions": dict(Counter(row[0] for row in program.values())),
              "float_opcode_pcs": float_pcs, "visited_pcs": len(visited),
              "unvisited_pcs": [hex(pc) for pc in sorted(set(program) - visited)],
              "bad_launch_zero_dma": list(malformed),
              "execution_model": "scalar CL subset with sequential branches, IEEE RN float, literal LD/ST and fenced DMA",
              "cases": result}
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
