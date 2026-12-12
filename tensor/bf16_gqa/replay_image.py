"""Replay this linked XtDK image under bounded, sequential integer and DMA semantics."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/kl1"))
from extract_image import image


MASK = (1 << 32) - 1
STACK = (15936, 16256)
STAGE = "k2rt_bf16_kv_append"
RAW_SHA = "8280e0808f88e5b2d726081f3ef0ca3d267ce19ec3e5f25faacc236efbebf690"


def signed(x):
    return x if x <= 0x7fffffff else x - (1 << 32)


def read(build):
    code = (build / "append.bin").read_bytes()
    assert sha256(code).hexdigest() == RAW_SHA and code == image((build / "append.elf").read_bytes())
    disasm = (build / "append.asm").read_text()
    assert f"00000000 {STAGE}:" in disasm and (build / "append.entry").read_text().strip() == STAGE
    prog = []
    for line in disasm.splitlines():
        match = re.fullmatch(r"\s*([0-9a-f]+): ((?:[0-9a-f]{2} ){4})\s*(\w+)(?:\s+(.*))?", line)
        if match is None:
            continue
        offset = int(match[1], 16)
        assert offset == 4 * len(prog) and bytes.fromhex(match[2]) == code[offset+4:offset+8]
        op, args = match[3], (match[4] or "").split(" <")[0].split(", ")
        if op in ("bne", "beq"):
            dest = offset + int(args[2])
            assert not dest % 4 and 0 <= dest < len(code)-4 and f"+0x{dest:x}>" in line
        prog.append((op, args))
    assert 4 + len(prog)*4 == len(code) and code[:4] == bytes.fromhex("040000f0")
    assert prog[-1][0] == "ret" and code[-4:] == bytes.fromhex("010000fc")
    assert prog[1:3] == [("addi", ["sp", "zero", "16256"]), ("addi", ["sp", "sp", "-320"])]
    return code, prog


def replay(prog, cluster, core, gm, bases, *, extra_params=(), stack=STACK, cores=16):
    if not __debug__:
        raise RuntimeError("instruction replay requires assertions")
    params = [cluster, 4, cores]
    for base in bases:
        params.extend((base & MASK, base >> 32))
    params.extend(extra_params)
    regs = {"zero": 0}
    local = {}
    pc = 0
    dma, high, pending = [], None, False

    def get(arg):
        return regs[arg] if arg in regs else int(arg)

    def mem(arg):
        off, base = arg[:-1].split("(")
        return get(base) + int(off)

    def put(dest, value):
        if dest != "zero":
            regs[dest] = value & MASK

    for steps in range(12000):
        assert 0 <= pc < len(prog)
        op, args = prog[pc]
        pc += 1
        dst = args[0]
        if op == "ret":
            assert not pending and regs["sp"] == stack[1]
            return dma, steps + 1
        if op == "rset":
            assert pc == 1
        elif op == "load_param":
            put(dst, params[get(args[1])])
        elif op == "core_id":
            put(dst, core)
        elif op == "cfg_haddr":
            high = get(dst)
        elif op == "mfence":
            assert pending
            pending = False
        elif op in ("l_gm2lm", "s_lm2gm"):
            assert high is not None and not pending
            n, lm, addr = get(dst), get(args[1]), (high << 32) + mem(args[2])
            assert n and not (n % 64 or lm % 64 or addr % 64) and stack[0] <= lm < lm+n <= stack[1]
            region, = [(i, addr-base) for i, base in enumerate(bases)
                       if base <= addr and addr+n <= base+len(gm[i])]
            i, off = region
            assert (i == 2) == (op == "s_lm2gm")
            if i != 2:
                for j in range(0, n, 4):
                    local[lm+j], = struct.unpack_from("<I", gm[i], off+j)
            else:
                for j in range(0, n, 4):
                    struct.pack_into("<I", gm[i], off+j, local[lm+j])
            dma.append((i, off, n))
            pending = True
            high = None
        elif op in ("lw_lm","sw_lm"):
            addr = mem(args[1])
            assert not pending and stack[0] <= addr <= stack[1]-4 and not addr % 4
            if op=="lw_lm":
                put(dst, local[addr])
            else:
                local[addr]=get(dst)
        elif op in ("beq", "bne"):
            if (get(dst) == get(args[1])) == (op == "beq"):
                pc += int(args[2])//4 - 1
        else:
            if op == "andi" and dst == "zero" and args[2] == "0":
                continue
            a, b = get(args[1]), get(args[2])
            if op in ("addi", "add"):
                value = a + b
            elif op == "sub":
                value = a - b
            elif op == "mul":
                value = a * b
            elif op in ("sll","slli"):
                value = a << (b & 31)
            elif op == "srli":
                value = a >> (b & 31)
            elif op in ("andi", "and"):
                value = a & b
            elif op in ("or","ori"):
                value = a | b
            elif op == "seteq":
                value = int(a == b)
            elif op == "setgt":
                value = int(signed(a) > signed(b))
            elif op == "setlt":
                value = int(signed(a) < signed(b))
            else:
                raise ValueError("unexpected instruction " + op)
            put(dst, value)
    raise ValueError("instruction limit")


def test(build):
    code, prog = read(build)
    layouts = ((0x1100020000, 0x2200040000, 0x3300060000),
               (0x11ffffffc0, 0x22fffffe00, 0x33fffffc00))
    valid = [(a,b,c,q,kv,0) for q,kv in ((16,8),(28,4))
             for a,b,c in ((0,1,1),(1,2,4),(7,9,16),(2,253,256))]
    invalid = [(4,1,4,16,8,0),(3,2,4,28,4,0),(0,1,4,16,4,0),(0,1,4,16,8,1)]
    results = []
    for first,count,slots,query,heads,reserved in valid + invalid:
        accepted = (first,count,slots,query,heads,reserved) in valid
        control = struct.pack("<16I", first,count,slots,query,heads,reserved,*(0,)*10)
        source = bytes((17*j+103*(j>>7)) & 255 for j in range(2*count*heads*256))
        row, plane = heads*256, slots*heads*256
        gold = bytearray([0xa5])*(2*plane)
        if accepted:
            for i in range(2):
                start = i*plane + first*row
                gold[start:start+count*row] = source[i*count*row:(i+1)*count*row]
        for bases in layouts:
            dst = bytearray([0xa5])*(2*plane)
            ops = instructions = 0
            for cluster in range(4):
                for core in range(16):
                    actual, steps = replay(prog, cluster,core,(control,source,dst),bases)
                    expected = [(0,0,64)]
                    if accepted:
                        stride = count*heads
                        for i in range(cluster*16+core,2*stride,64):
                            kind, coordinate = divmod(i,stride)
                            expected += [(1,i*256,256),(2,kind*plane+first*row+coordinate*256,256)]
                    assert actual == expected, (first,count,slots,cluster,core,actual,expected)
                    ops += len(actual)
                    instructions += steps
            assert dst == gold
            results.append(dict(start=first,rows=count,page_tokens=slots,q=query,kv=heads,accepted=accepted,
                                bases=[hex(x) for x in bases],dma_operations=ops,instructions=instructions))
    return dict(image_sha256=RAW_SHA, bytes=len(code), object_instructions=len(prog),
                entry=STAGE, linked_pc=0, scratch_bytes=STACK[1]-STACK[0],
                address_layouts=len(layouts), valid_cases=len(valid), invalid_cases=len(invalid),
                results=results, scope="sequential model of linked disassembly, no device execution")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("assertions required")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path)
    args = cli.parse_args()
    print(json.dumps(test(args.build), indent=2))
