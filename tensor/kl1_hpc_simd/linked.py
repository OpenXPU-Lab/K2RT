# SPDX-License-Identifier: Apache-2.0
"""Admit and replay scalar CL instructions and selected SDK vector arithmetic."""

from math import copysign, inf
from operator import add, mul, xor

from tensor.kl1_attention12.proof import FLOAT, INTEGER, MEMORY
from tensor.kl1_flow9.proof import BRANCH, MASK, STACK_TOP, normalize_listing
from tensor.kl1_hpc_split.proof import Linked, instructions
from tensor.kl1_isa8.admission import admit_linked, decode
from tensor.kl1_paged13.contract import F32, U32

from .contract import digest, require


VECTORS = {"svadd_s": (0x0c000001, add), "svmul_s": (0x0c000000, mul),
           "vvadd_s": (0x0c000002, add), "vvmul_s": (0x0c000003, mul)}


def linked(build, name, vector_ops=None, *, reuse_helper=False):
    a, b = build / "a", build / "b"
    require(a.is_dir() and b.is_dir() and not a.samefile(b), "independent KL1 package directories")
    cold = []
    for directory in (a, b):
        files = {ext: (directory / f"{name}.{ext}").read_bytes() for ext in ("bin", "elf", "ll", "asm", "sections")}
        banner = f"/{directory.name}/{name}.elf:\tfile format ELF32-xpu".encode("ascii")
        for key in ("asm", "sections"):
            files[key] = normalize_listing(files[key].replace(banner, b"/block.elf:\tfile format ELF32-xpu", 1))
        cold.append(files)
    require(cold[0] == cold[1], "cold image, LLVM IR, listing, or ELF differs")
    files = cold[0]
    image, asm = files["bin"], files["asm"].decode("ascii")
    identity = admit_linked(files["elf"], asm, image=image, engine="cl")
    rows = decode(image, asm, section="KERNEL")
    entry = int(rows[0]["operands"].partition("<")[0], 0)
    frame = -int(rows[entry + 8]["operands"].split(",")[-1], 0)
    require(0 < frame <= STACK_TOP and frame % 64 == 0, "KL1 static LM span")
    allowed = ({"svadd_s"} if name == "simd" else set()) if vector_ops is None else set(vector_ops)
    vectors = {pc: row for pc, row in rows.items() if row["op"] in VECTORS}
    require({row["op"] for row in vectors.values()} == allowed, "unexpected linked vector instruction set")
    calls = [pc for pc, row in rows.items() if row["op"] == "jal"]
    extra_calls = calls[1:] if reuse_helper else ()
    code = instructions({pc: row for pc, row in rows.items() if pc not in vectors and pc not in extra_calls},
                        entry, frame, len(image))
    if extra_calls:
        target = int(code[calls[0]][1][0])
        for pc in extra_calls:
            row = rows[pc]
            immediate = int(row["operands"].partition("<")[0].strip(), 0)
            word = int.from_bytes(bytes.fromhex(row["bytes"]), "little")
            require(entry < pc < target and immediate == target and word == 0xf8000000 | target,
                    "unexpected extra linked helper destination")
            code[pc] = ("jal", (str(target),))
    for pc, row in vectors.items():
        word = int.from_bytes(bytes.fromhex(row["bytes"]), "little")
        args = tuple(part.strip() for part in row["operands"].split(","))
        require(word & 0xfc0007ff == VECTORS[row["op"]][0] and len(args) == 3
                and all(arg.startswith("r") and arg[1:].isdigit() for arg in args), "unexpected raw SIMD opcode")
        encoded = ((word >> 11) & 31, (word >> 21) & 31, (word >> 16) & 31)
        require(encoded == tuple(int(arg[1:]) for arg in args), "SIMD operands do not decode to the bound registers")
        code[pc] = (row["op"], args)
    require(len(code) == identity.decoded_words, "full linked instruction coverage")
    return Linked(code, entry, frame,
                  {**{key: digest(payload) for key, payload in files.items()}, "words": identity.decoded_words,
                   "entry": entry, "stack_bytes": frame, "image_bytes": len(image), "simd_sites": len(vectors)})


def float_word(number):
    try:
        return U32.unpack(F32.pack(number))[0]
    except OverflowError:
        return U32.unpack(F32.pack(copysign(inf, number)))[0]


def real(word):
    return F32.unpack(U32.pack(word))[0]


def walk(image, fields, bases, cluster, lane, memory, *, clusters=4, cores=16):
    arguments = (cluster, clusters, cores, *(part for base in bases for part in (base & MASK, base >> 32)), *fields)
    regs, lm, trace = {"zero": 0}, {}, []
    pc, high, pending, return_pc = 0, None, None, None
    lower = STACK_TOP - image.frame
    vector_steps = 0

    def value(arg):
        return regs[arg] if arg[0].isalpha() else int(arg, 0)

    def set_reg(arg, data):
        if arg != "zero":
            regs[arg] = data & MASK

    def address(arg):
        displacement, register = arg.removesuffix(")").split("(")
        return (int(displacement, 0) + value(register)) & MASK

    def check_lm(begin, count):
        require(lower <= begin <= STACK_TOP - count and begin % count == 0, "outside aligned local-memory span")
        require(pending is None or begin >= pending[1] or begin + count <= pending[0], "LM read or write before fence")
        return begin

    for count in range(45_000_000):
        require(pc in image.code, "execution jumped outside the linked image")
        op, args = image.code[pc]
        next_pc = pc + 4
        if op == "ret":
            require(pending is None and return_pc is None and regs["sp"] == STACK_TOP, "unretired return")
            return trace, count + 1, vector_steps
        if op in BRANCH:
            if BRANCH[op](value(args[0]), value(args[1])):
                next_pc = pc + value(args[2])
        elif op == "j":
            next_pc = pc + value(args[0])
        elif op == "jal":
            require(pending is None and return_pc is None, "nested or unfenced helper")
            return_pc = next_pc
            set_reg("r31", return_pc)
            next_pc = value(args[0])
        elif op == "jr":
            require(return_pc is not None and value(args[0]) == return_pc, "helper return address")
            next_pc, return_pc = return_pc, None
        elif op == "rset":
            require(pc == image.entry and args == ("zero",), "register reset outside entry")
        elif op == "core_id":
            set_reg(args[0], lane)
        elif op == "load_param":
            offset = value(args[1])
            require(0 <= offset < len(arguments), "argument read outside ABI")
            set_reg(args[0], arguments[offset])
        elif op == "lw_lm":
            set_reg(args[0], lm[check_lm(address(args[1]), 4)])
        elif op == "sw_lm":
            lm[check_lm(address(args[1]), 4)] = value(args[0])
        elif op == "cfg_haddr":
            require(pending is None, "address window changed before fence")
            high = value(args[0])
        elif op in MEMORY:
            size, stack, low = value(args[0]), value(args[1]), address(args[2])
            require(pending is None and high is not None and 0 <= high < 16 and size > 0
                    and size % 64 == stack % 64 == low % 64 == 0 and lower <= stack <= STACK_TOP - size
                    and low + size <= 1 << 32, f"DMA span and fence at PC {pc:#x}")
            remote = (high << 32) | low
            if op == "l_gm2lm":
                for byte, word in enumerate(memory.read(remote, size)):
                    lm[stack + byte * 4] = word
            else:
                memory.write(remote, tuple(lm[stack + i] for i in range(0, size, 4)))
            pending = stack, stack + size
            trace.append((op, remote, size))
        elif op == "mfence":
            require(pending is not None, "empty DMA fence")
            pending = None
        elif op in VECTORS:
            dest, first, second = map(value, args)
            check_lm(dest, 32)
            check_lm(second, 32)
            require(dest != second, "vector arithmetic source and destination overlap")
            binary = VECTORS[op][1]
            if op in ("vvadd_s", "vvmul_s"):
                check_lm(first, 32)
                require(dest != first, "vector arithmetic source and destination overlap")
                values = tuple(float_word(binary(real(lm[first + i]), real(lm[second + i]))) for i in range(0, 32, 4))
            else:
                values = tuple(float_word(binary(real(first), real(lm[second + i]))) for i in range(0, 32, 4))
            for lane, word in enumerate(values):
                lm[dest + 4 * lane] = word
            vector_steps += 1
        elif op in FLOAT:
            first, second = (real(value(arg)) for arg in args[1:])
            out = FLOAT[op][1](first, second)
            set_reg(args[0], out if type(out) is bool else float_word(out))
        elif op == "andi" and args[0] == "zero" and args[2] == "0":
            pass
        else:
            compute = mul if op == "muli" else xor if op in ("xor", "xori") else INTEGER[op]
            set_reg(args[0], compute(value(args[1]), value(args[2])))
        pc = next_pc
    raise ValueError("worker exceeded bounded replay instruction count")
