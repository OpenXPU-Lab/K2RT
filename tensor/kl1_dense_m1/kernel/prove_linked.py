#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Trace the admitted Linked KL1 words with a checked scalar CL subset model."""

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

from test_host import fixtures


MASK = 0xFFFFFFFF
WORD = Struct("<I")
FLOAT = Struct("<f")
ENTRY = "k2rt_dense_q6k_q8k_m1"
ROOT = Path(__file__).resolve().parent
GUARD = ROOT.parents[1] / "k2lowbits-261214/runs/iq3sr03-guard/admission.py"
OPS = frozenset("add add_s addi and andi beq blt bne cfg_haddr core_id fix2float j l_gm2lm load_param lw_lm mfence mul mul_s muli or ori ret rset s_lm2gm seteq setgt setlt setne slli sra srl srli sub sw_lm".split())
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
    if op in ("addi", "andi", "ori", "muli", "slli", "srli", "beq", "bne", "blt"):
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
        if op == "j" or op in ("beq", "bne", "blt"):
            if op == "j":
                pc = args[0]
                continue
            a, b, offset = args
            taken = (registers[a] == registers[b] if op == "beq" else
                     registers[a] != registers[b] if op == "bne" else signed(registers[a]) < signed(registers[b]))
            if taken:
                next_pc = pc + offset
        elif op == "lw_lm" or op == "sw_lm":
            data, base, offset = args
            loc = registers[base] + offset
            if not 6400 <= loc <= len(lm) - 4 or loc & 3 or dma_pending:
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
            require(not (address | loc | length) & 63 and length > 0 and 6400 <= loc <= len(lm) - length,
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
            elif op == "mul" or op == "muli": value = a * b
            elif op == "slli": value = a << (b & 31)
            elif op == "srl" or op == "srli": value = a >> (b & 31)
            elif op == "sra": value = signed(a) >> (b & 31)
            elif op == "seteq": value = a == b
            elif op == "setne": value = a != b
            elif op == "setgt": value = signed(a) > signed(b)
            elif op == "setlt": value = signed(a) < signed(b)
            elif op == "fix2float": value = iword(signed(a))
            elif op == "mul_s": value = iword(float_at(a) * float_at(b))
            elif op == "add_s": value = iword(float_at(a) + float_at(b))
            else: raise ValueError(f"unmodeled arithmetic {op}")
            registers[dest] = value & MASK
        registers[0] = 0
        pc = next_pc
    require(trace_dma == expected_dma, f"missing DMA for cluster {params[0]}, core {core}")
    return steps, lm_min, lm_max, executed


def words_for(cluster, clusters, cores, addresses):
    words = [cluster, clusters, cores]
    for address in addresses:
        words.extend((address & MASK, address >> 32))
    return words


def expected_transfers(addresses, cluster, core):
    first = (core * 4 + cluster) * 16
    w, x, sums, y = addresses
    return [(0xfb8, "l_gm2lm", x, 13952, 2304),
            *((0x137c, "l_gm2lm", w + (first + i) * 1680, 7232, 6720) for i in range(0, 16, 4)),
            (0x19c0, "s_lm2gm", sums + first * 32, 6720, 512),
            (0x1a0c, "s_lm2gm", y + first * 4, 6656, 64)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("ref", type=Path)
    parser.add_argument("--guard", default=GUARD, type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", action="append", help="repeat for selected fixtures, omit for all")
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location("kl1_admission", args.guard)
    admission = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = admission
    spec.loader.exec_module(admission)

    identity = []
    listing = None
    for arm in ("a", "b"):
        prefix = args.build / arm / "dense_q6k"
        asm = prefix.with_suffix(".asm")
        proof = admission.admit_files(prefix.with_suffix(".elf"), asm, image=prefix.with_suffix(".bin"), engine="cl")
        require(len(re.findall(r"(?m)^00000004 " + ENTRY + r":$", asm.read_text())) == 1, "entry symbol not at PC 4")
        arm_listing = admission.decode(prefix.with_suffix(".bin").read_bytes(), asm, section="KERNEL")
        require(listing is None or listing == arm_listing, "A/B linked listing mismatch")
        listing = arm_listing
        identity.append(asdict(proof))
    require(identity[0] == identity[1], "A/B image mismatch")
    program = {pc: operands(row) for pc, row in listing.items()}
    require(program[0] == ("j", 4) and program[4] == ("rset", 0), "invalid PC0 trampoline")
    require({pc for pc, row in program.items() if row[0] in DMA} == {0xfb8, 0x137c, 0x19c0, 0x1a0c}, "changed DMA instructions")
    require({pc for pc, row in program.items() if row[0] in {"fix2float", "mul_s", "add_s"}} ==
            {0x1870, 0x18a4, 0x18a8, 0x18ac, 0x18b4}, "changed FP32 instruction sequence")

    # Deliberately use different GM high addresses and an aligned offset close
    # to bit 31 for W. No XRE, SDK runtime or device interfaces are accessible.
    addresses = (0x180000000, 0x240000000, 0x380100000, 0x480200000)
    w, x, s, y = addresses
    malformed = [(0, 4, 16, (0, x, s, y)), (0, 4, 16, (w + 4, x, s, y)),
                 (0, 4, 16, (0x1FFFF0000, x, s, y)), (0, 4, 16, (w, 1 << 36, s, y)),
                 (0, 4, 16, (w, w + 0x100, s, y)), (0, 4, 16, (w, x, s, s + 0x100)),
                 (0, 3, 16, addresses), (0, 4, 8, addresses), (4, 4, 16, addresses)]
    visited = set()
    for cluster, clusters, cores, pointers in malformed:
        visited |= trace(program, words_for(cluster, clusters, cores, pointers), 0, {}, [])[3]
    for cluster in range(4):
        for core in range(2, 16):
            visited |= trace(program, words_for(cluster, 4, 16, addresses), core, {}, [])[3]
    result = {}
    for label, weight, activation, expected_sums, expected_logits in fixtures(args.ref):
        if args.case and label not in args.case:
            continue
        buffers = {w: weight, x: activation, s: bytearray(4096), y: bytearray(512)}
        results = []
        for cluster in range(4):
            for core in range(2):
                execution = trace(program, words_for(cluster, 4, 16, addresses), core, buffers,
                                  expected_transfers(addresses, cluster, core))
                results.append(execution[:3])
                visited |= execution[3]
        require((buffers[s], buffers[y]) == (expected_sums, expected_logits), f"linked outputs differ at {label}")
        result[label] = {"instructions": sum(row[0] for row in results), "lm_lo": min(row[1] for row in results),
                         "lm_hi_exclusive": max(row[2] for row in results), "gm_dma_checks": 56,
                         "input_sha256": [sha256(data).hexdigest() for data in (weight, activation)],
                         "sums_sha256": sha256(expected_sums).hexdigest(), "logits_sha256": sha256(expected_logits).hexdigest()}
        print(f"PASS linked {label} with {result[label]['instructions']} modeled instructions", flush=True)
    require(result and (args.case is None or set(result) == set(args.case)), "missing requested cases")
    report = {"arms": identity, "entry": ENTRY, "entry_pc": 4, "upload_pc": 0,
              "guard_sha256": sha256(args.guard.read_bytes()).hexdigest(), "static_instructions": dict(Counter(row[0] for row in program.values())),
              "visited_pcs": len(visited), "unvisited_pcs": [hex(pc) for pc in sorted(set(program) - visited)],
              "malformed_cases": len(malformed), "inactive_worker_cases": 56,
              "execution_model": "scalar CL subset with sequential branches, IEEE RN float, literal LD/ST and fenced DMA",
              "cases": result}
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
