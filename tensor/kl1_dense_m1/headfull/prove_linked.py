#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Trace the admitted full-head KL1 image with the checked scalar CL model."""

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
ENTRY = "k2rt41_q6k_head_m1"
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
            if not 6912 <= loc <= len(lm) - 4 or loc & 3 or dma_pending:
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
            require(not (address | loc | length) & 63 and length > 0 and 6912 <= loc <= len(lm) - length,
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


class RepeatedNaNPanel(bytes):
    """Read-only synthetic weight region, with one nonfinite half in each row."""

    def __init__(self, n):
        self.bytes = n * 1680
        row = bytearray(1680)
        row[209] = 0x7c
        self.panel = bytes(row) * 4

    def __len__(self):
        return self.bytes

    def __getitem__(self, item):
        require(item.start % 6720 == 0 and item.stop - item.start == 6720, "invalid synthetic panel read")
        return self.panel


def words_for(cluster, clusters, cores, addresses, k, n):
    words = [cluster, clusters, cores]
    for address in addresses:
        words.extend((address & MASK, address >> 32))
    return words + [k, n]


def expected_transfers(addresses, cluster, core, n, valid_x=True):
    worker = core * 4 + cluster
    w, x, y = addresses
    if worker >= n // 16:
        return []
    transfers = [(0x994, "l_gm2lm", x, 13952, 2304)]
    for tile in range(worker, n // 16, 64):
        if valid_x:
            first = tile * 16
            transfers.extend((0xd64, "l_gm2lm", w + (first + group) * 1680, 7232, 6720)
                             for group in range(0, 16, 4))
        transfers.append((0x139c, "s_lm2gm", y + tile * 64, 7168, 64))
    return transfers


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
        prefix = args.build / arm / "head_q6k"
        asm = prefix.with_suffix(".asm")
        image = prefix.with_suffix(".bin").read_bytes()
        proof = admission.admit_files(prefix.with_suffix(".elf"), asm, image=prefix.with_suffix(".bin"), engine="cl")
        require(len(re.findall(r"(?m)^00000004 " + ENTRY + r":$", asm.read_text())) == 1, "entry symbol not at PC 4")
        arm_listing = admission.decode(image, asm, section="KERNEL")
        require(listing is None or listing == arm_listing, "A/B linked listing mismatch")
        listing = arm_listing
        padded = image + bytes((-len(image)) % 64)
        identity.append(dict(asdict(proof), upload_bytes=len(padded), upload_sha256=sha256(padded).hexdigest()))
    require(identity[0] == identity[1], "A/B image mismatch")
    program = {pc: operands(row) for pc, row in listing.items()}
    require(program[0] == ("j", 4) and program[4] == ("rset", 0), "invalid PC0 trampoline")
    require(program[8] == ("addi", 29, 0, 16256) and program[12] == ("addi", 29, 29, -9344), "changed linked frame")
    require({pc for pc, row in program.items() if row[0] in DMA} == {0x994, 0xd64, 0x139c}, "changed DMA sites")
    float_pcs = {"add_s": (0xe6c, 0xedc), "mul_s": (0xed0, 0xed8), "fix2float": (0xed4,)}
    for op, positions in float_pcs.items():
        require(tuple(pc for pc, row in program.items() if row[0] == op) == positions, f"changed {op} sequence")
    for pc, (op, *fields) in program.items():
        if op in {"beq", "bne", "blt"}:
            require(pc + fields[-1] in program, f"invalid branch target at {pc:#x}")

    n_full = 248320
    addresses = (0x180000000, 0x240000000, 0x380100000)
    w, x, y = addresses
    malformed = {
        "grid-clusters": (0, 3, 16, 0, addresses, 2048, n_full),
        "grid-cores": (0, 4, 8, 0, addresses, 2048, n_full),
        "cluster-index": (4, 4, 16, 0, addresses, 2048, n_full),
        "core-index": (0, 4, 16, 16, addresses, 2048, n_full),
        "k": (0, 4, 16, 0, addresses, 2047, n_full),
        "n": (0, 4, 16, 0, addresses, 2048, n_full + 1),
    }
    for i, slot in enumerate(("weight", "x", "y")):
        pointers = list(addresses)
        extent = (417177600, 2336, 993280)[i]
        first_bad_block = ((((i + 2) << 32) - extent) & ~255) + 256
        for mode, addr in (("null", 0), ("unaligned", pointers[i] + 64), ("outside-36-bit", 1 << 36),
                           ("cross-4gib", first_bad_block)):
            pointers[i] = addr
            malformed[f"{slot}-{mode}"] = (0, 4, 16, 0, tuple(pointers), 2048, n_full)
    for name, pointers in {"overlap-w-x": (w, w + 256, y), "overlap-w-y": (w, x, w + 256),
                           "overlap-x-y": (w, x, x + 256)}.items():
        malformed[name] = (0, 4, 16, 0, pointers, 2048, n_full)
    visited = set()
    for cluster, clusters, cores, core, pointers, k, n in malformed.values():
        visited |= trace(program, words_for(cluster, clusters, cores, pointers, k, n), core, {}, [])[3]

    original_w, activation, real_y = ((args.ref / name).read_bytes() for name in ("raw.bin", "q8.bin", "y.bin"))
    require(tuple(map(len, (original_w, activation, real_y))) == (215040, 2336, 512), "fixture extent mismatch")
    nan = WORD.pack(0x7fc00000)
    bad_x = WORD.pack(1) + activation[4:]
    cases = [("real-n128", addresses, original_w, activation, real_y, True),
             ("bad-x-n128", addresses, original_w, bad_x, nan * 128, False)]
    for n in (4096, n_full):
        # W and Y exactly end at 4 GiB boundaries. Every W panel is still read
        # in the real linked tile loop. A nonfinite d6 returns one NaN per row
        # before dot arithmetic so all full-head addresses can be replayed.
        edge = ((2 << 32) - n * 1680, (3 << 32) - 2560, (4 << 32) - n * 4)
        cases.append((f"dma-edge-n{n}", edge, RepeatedNaNPanel(n), activation, nan * n, True))
    result = {}
    for label, bases, wcase, xcase, reference, valid in cases:
        n = len(reference) // 4
        buffers = {bases[0]: wcase, bases[1]: xcase, bases[2]: bytearray([0xa5]) * len(reference)}
        results = []
        read_x = read_w = write_y = 0
        tile_counts = []
        for cluster in range(4):
            for core in range(16):
                transfers = expected_transfers(bases, cluster, core, n, valid)
                execution = trace(program, words_for(cluster, 4, 16, bases, 2048, n), core, buffers, transfers)
                read_x += sum(pc == 0x994 for pc, _, _, _, _ in transfers)
                read_w += sum(pc == 0xd64 for pc, _, _, _, _ in transfers)
                count = sum(pc == 0x139c for pc, _, _, _, _ in transfers)
                write_y += count
                tile_counts.append(count)
                results.append(execution[:3])
                visited |= execution[3]
        actual = buffers[bases[2]]
        require(actual == reference, f"linked outputs differ at {label}")
        result[label] = {"instructions": sum(row[0] for row in results), "lm_lo": min(row[1] for row in results),
                         "lm_hi_exclusive": max(row[2] for row in results), "worker_traces": len(results),
                         "active_workers": read_x, "x_reads": read_x, "w_reads": read_w, "y_writes": write_y,
                         "gm_to_lm_bytes": read_x * 2304 + read_w * 6720, "lm_to_gm_bytes": write_y * 64,
                         "min_tiles_per_worker": min(tile_counts), "max_tiles_per_worker": max(tile_counts),
                         "f32_words": n, "q8_sha256": sha256(xcase).hexdigest(),
                         "actual_sha256": sha256(actual).hexdigest(), "expected_sha256": sha256(reference).hexdigest()}
        if not isinstance(wcase, RepeatedNaNPanel):
            result[label]["weight_sha256"] = sha256(wcase).hexdigest()
        print(f"PASS linked {label} with {n} FP32 words and {read_x + read_w + write_y} checked DMA calls", flush=True)

    report = {"arms": identity, "entry": ENTRY, "entry_pc": 4, "upload_pc": 0, "lm_frame_bytes": 9344,
              "guard_sha256": sha256(args.guard.read_bytes()).hexdigest(), "static_instructions": dict(Counter(row[0] for row in program.values())),
              "visited_pcs": len(visited), "unvisited_pcs": [hex(pc) for pc in sorted(set(program) - visited)],
              "malformed_no_dma_cases": list(malformed), "float_opcode_pcs": float_pcs,
              "execution_model": "scalar CL subset with sequential branches, IEEE RN float, literal LD/ST and fenced DMA",
              "cases": result}
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
