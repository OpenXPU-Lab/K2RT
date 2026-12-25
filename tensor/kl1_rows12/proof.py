# SPDX-License-Identifier: Apache-2.0
"""Replay the reviewed KL1 row images with bounded DMA and FP32 instructions."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from math import ldexp
from operator import add, mul, sub
from pathlib import Path
import re
from struct import pack, unpack

from tensor.kl1_bridge11.proof import ALU, DMA
from tensor.kl1_flow9.proof import BRANCH, MASK, STACK_TOP
from tensor.kl1_isa8.admission import admit_linked, decode, require
from .contract import ADD, BASES, CLUSTERS, CORES, F32, RMS, SHIFT_BIAS, SYMBOLS, U32, Rows
from .contract import f32, physical, reference, validate_addresses


HEADER = "a899493d0cc14b04b38a2f41eb0f55f28b56b6d107003512006bedfa028c864d"
# Source, raw KERNEL, ELF, LLVM IR and normalized decoder listing.
PINS = {
    "rows": ("dc35b2930dfa42539f2cf5c4bc84e8491f4ba3a0f4b61fbac0ea0b36f8f76996",
             "a78a17dc38730884a35a56692f534e1357e2cecae30c68cc1eb8dcaffda11b16",
             "52ead5de61bc9f07ded09e9cf7ad01608015128626b3ff565170726e12d8b3ac",
             "da8b68e2b1c2555ec1b7b02e1dbcc1661fe49ea539049c4055f1e7c5f35b6007",
             "b65ff5dedf3beaed76598813c7ef092d28fd9b902ca041e6ac74e46bc4401820"),
    "gather": ("887576841afe82d3e483e2b31af3c4eb15b85731ceca1d19c351205b13597420",
               "fde8934269b1340fd3ab143e666f1d1fe01adedf4eed51c2fd969e124aca7901",
               "b078b09162022cc435e7c83ad994734eea79f7bff9e475d8d7a93495c5342b22",
               "76c5dfdcb70ed31f6ea44c5dbc585b8ac32e494d9dee70d70e87de41bee0ad1a",
               "e0b5714cd6929097b0cad2c6a52af2c2a77e3a588b692262181f40f7bfc35e1f"),
    "strided": ("65b4640a8efb7810336e53d04046abf90ca450568c0cdfef7dbe0eee21cc5910",
                "27ce743131c61dae0290deb01aadc0087cf90ec34b9940dd23942789d392f3ff",
                "1a0829c21adb96f6976e6a42d09cb9ed8ee354f95b27f77d8ac4f75b72bdae30",
                "92c1c3567270f2c21b299d8f0efddf4845e8315ad7798601d8fc1a680dbbd9c9",
                "60bafe3dd8cd6eb7789db3a5fd3306b0be84cc9fdc320c51763fe2224189bd3f"),
}
FRAME = {"rows":2816,"gather":576,"strided":640}
FP32 = {"add_s":(0x04000000,add),"sub_s":(0x04000001,sub),"mul_s":(0x04000002,mul)}
MEMORY = frozenset(DMA.values())
KNOWN = {*ALU,*BRANCH,*FP32,*MEMORY,"cfg_haddr","mfence","core_id","load_param","lw_lm","sw_lm","rset","j","ret"}


def digest(data):
    return sha256(data).hexdigest()


def linked(root, kind):
    here = Path(__file__).parent
    source,*pinned = PINS[kind]
    require(digest((here/"common.h").read_bytes()) == HEADER and digest((here/f"{kind}.xpu").read_bytes()) == source,
            "row source identity")
    a,b = (root/side for side in ("a","b"))
    require(a.is_dir() and b.is_dir() and not a.samefile(b),"row independent builds")
    reviewed = []
    for arm in (a,b):
        raw,elf,ir,listing = ((arm/f"{kind}.{suffix}").read_bytes() for suffix in ("bin","elf","ll","asm"))
        pattern = rb"(?m)^/[^\r\n]+/" + kind.encode() + rb"\.elf:"
        listing,count = re.subn(pattern,kind.encode()+b".elf:",listing)
        require(count == 1 and [digest(x) for x in (raw,elf,ir,listing)] == pinned,"row artifact identity")
        text = listing.decode("ascii")
        admission = admit_linked(elf,text,image=raw,engine="cl")
        ir = ir.decode("ascii")
        require('target triple = "xpu-baidu-none-gnu"' in ir and '"unsafe-fp-math"="false"' in ir and
                not re.search(r"\b(?:fadd|fsub|fmul) fast\b|@llvm\.f(?:ma|muladd)",ir), "row target and FP32 rounding")
        sig = re.search(rf"define dso_local xpu_kernel void @{SYMBOLS[kind]}\(([^\n]+)\) local_",ir)
        want = ["float addrspace(1)*"]*3+["i32 addrspace(1)*"]*2 if kind == "rows" else ["i32 addrspace(1)*"]*2
        require(sig is not None and [arg.rsplit(" ",1)[0] for arg in sig[1].split(", ")] ==
                want+["i32"]*(5 if kind == "strided" else 4),
                "row kernel ABI")
        reviewed.append((raw,text,admission))
    require(reviewed[0] == reviewed[1],"row dual builds differ")
    raw,text,admission = reviewed[0]
    code = {}
    for pc,row in decode(raw,text,section="KERNEL").items():
        op = row["op"]
        word = int.from_bytes(bytes.fromhex(row["bytes"]),"little")
        require(op in KNOWN and DMA.get(word & 0xfc000000) == (op if op in MEMORY else None), f"row opcode at {pc:#x}")
        if op in FP32:
            require(kind == "rows" and word & 0xfc0007ff == FP32[op][0],f"row scalar FP32 opcode at {pc:#x}")
        elif op == "cfg_haddr":
            require(word & 0xfc00003f == 0xfc000006,"row address configuration opcode")
        elif op == "mfence":
            require(word == 0xfc000002,"row fence opcode")
        operands = row["operands"].partition("<")[0].strip()
        code[pc] = op,tuple(part.strip() for part in operands.split(",")) if operands else ()
    require(code[12] == ("addi",("sp","sp",str(-FRAME[kind]))),"row static LM frame")
    return raw,code,admission


def walk(code, frame, scalars, bases, cluster, lane, memory, *, clusters=CLUSTERS, cores=CORES):
    parameters = (cluster,clusters,cores,*(word for b in bases for word in (b & MASK,b >> 32)),*scalars)
    registers,scratch,events = {"zero":0},{},[]
    pc,high,pending = 0,None,None

    def val(text):
        return registers[text] if text[0].isalpha() else int(text,0)

    def reg(name,value):
        if name != "zero":
            registers[name] = value & MASK

    def address(text):
        off,base = text.removesuffix(")").split("(")
        return (int(off,0)+val(base)) & MASK

    def word_at(text):
        addr = address(text)
        require(STACK_TOP-frame <= addr < STACK_TOP and addr%4 == 0,"row scalar LM extent")
        require(pending is None or not pending[0] <= addr < pending[1],"row scalar access races DMA")
        return addr

    for _ in range(1_000_000):
        require(pc in code,"row branch outside KERNEL")
        op,args = code[pc]
        after = pc+4
        if op == "ret":
            require(pending is None and registers.get("sp") == STACK_TOP,"row return before DMA retirement")
            return events
        if op in BRANCH:
            after = pc+val(args[2]) if BRANCH[op](val(args[0]),val(args[1])) else after
        elif op == "j":
            after = pc+val(args[0])
        elif op == "load_param":
            index = val(args[1])
            require(0 <= index < len(parameters),"row entry parameter extent")
            reg(args[0],parameters[index])
        elif op == "core_id":
            reg(args[0],lane)
        elif op == "lw_lm":
            reg(args[0],scratch[word_at(args[1])])
        elif op == "sw_lm":
            scratch[word_at(args[1])] = val(args[0])
        elif op == "cfg_haddr":
            require(pending is None,"row address changed during DMA")
            high = val(args[0])
        elif op in MEMORY:
            size,lm,low = val(args[0]),val(args[1]),address(args[2])
            require(pending is None and high is not None and 0 <= high < 16 and size > 0 and
                    size%64 == lm%64 == low%64 == 0 and low+size <= 1<<32 and
                    STACK_TOP-frame <= lm < lm+size <= STACK_TOP,"row DMA pointer, size or overlap")
            gm = high<<32 | low
            if op == "l_gm2lm":
                for i,value in enumerate(memory.read(gm,size)):
                    scratch[lm+4*i] = value
            else:
                memory.write(gm,[scratch[lm+i] for i in range(0,size,4)])
            pending = lm,lm+size
            events.append((op,gm,size))
        elif op == "mfence":
            require(pending is not None,"row unexpected fence")
            pending = None
        elif op == "rset":
            require(pc == 4 and args == ("zero",),"row unexpected reset")
        elif op in FP32:
            operands = [F32.unpack(U32.pack(val(arg)))[0] for arg in args[1:]]
            out = f32(FP32[op][1](*operands))
            reg(args[0],U32.unpack(F32.pack(out))[0])
        elif op == "andi" and args[0] == "zero" and args[2] == "0":
            pass
        else:
            left,right = val(args[1]),val(args[2])
            if op in ("sll","srl","sra"):
                require(right <= 31,f"row invalid variable shift at {pc:#x}")
            reg(args[0],ALU[op](left,right))
        pc = after
    raise ValueError("row scalar replay exceeded its bound")


class Memory:
    def __init__(self, shape, bases, inputs):
        self.reads = dict(zip(bases[:len(inputs)],inputs,strict=True))
        self.outputs = {base:bytearray(size) for base,size in zip(bases[len(inputs):],shape.spans[len(inputs):],strict=True)}
        self.written = set()

    def read(self, address, size):
        for base,payload in self.reads.items():
            off = address-base
            if 0 <= off <= len(payload)-size:
                return unpack(f"<{size//4}I",payload[off:off+size])
        raise ValueError("row instruction reads outside the input views")

    def write(self, address, values):
        size = len(values)*4
        for base,payload in self.outputs.items():
            off = address-base
            if 0 <= off <= len(payload)-size:
                for word in range(address,address+size,4):
                    require(word not in self.written,"row outputs overlap between workers")
                    self.written.add(word)
                payload[off:off+size] = pack(f"<{len(values)}I",*values)
                return
        raise ValueError("row instruction writes outside its output views")


def expected(shape, bases, worker):
    if isinstance(shape,Rows):
        x,skip,y,packed,status = bases
        first = 4*worker
        if first >= shape.m:
            return []
        moves = []
        for row in range(first,min(first+4,shape.m)):
            moves.append(("l_gm2lm",x+row*512,shape.width*4))
            if shape.flags & ADD:
                moves.append(("l_gm2lm",skip+row*512,shape.width*4))
            moves.append(("s_lm2gm",y+row*512,512))
        moves.extend(("s_lm2gm",packed+(g*shape.pitch+first)*32,128) for g in range(shape.groups))
        moves.append(("s_lm2gm",status+64*worker,64))
        if worker == 0 and shape.pitch < 32:
            moves.append(("s_lm2gm",packed+shape.pitch*shape.groups*32,(32-shape.pitch)*32))
        return moves
    x,y = bases
    if shape.n%16 == 0:
        if worker >= shape.count:
            return []
        return [("l_gm2lm",x+shape.row_indices[worker]*512,shape.n*4),("s_lm2gm",y+worker*shape.n*4,shape.n*4)]
    if worker != 0:
        return []
    moves,used = [],0
    for r in shape.row_indices:
        moves.append(("l_gm2lm",x+r*512,((shape.n+15)&~15)*4))
        before,used = used,used+shape.n
        moves.extend(("s_lm2gm",y+64*i,64) for i in range(before//16,used//16))
    if used%16:
        moves.append(("s_lm2gm",y+64*(used//16),64))
    return moves


def fixtures(shape, bad=False):
    if not isinstance(shape,Rows):
        values = tuple((0x80000000 if (i+int(bad))%17 == 0 else 0x3f800000+i) for i in range(shape.m*128))
        return (pack(f"<{len(values)}I",*values),)
    x,r = (bytearray(b"\xef\xbe\x80\x7f"*(shape.m*128)) for _ in range(2))
    for i in range(shape.m):
        for j in range(shape.width):
            v = ldexp(((i*13+j*17)%277-138)+0.5,shape.shift_biased-SHIFT_BIAS)
            if shape.flags & RMS:
                v = ldexp(((i*13+j*17)%277-138)*0.03125,(i%6)-3)
            if j == 0:
                v = -0.0
            elif j == 1:
                v = 2**-149
            F32.pack_into(x,(i*128+j)*4,v)
            F32.pack_into(r,(i*128+j)*4,((j*7+i*3)%11-5)*0.03125)
    if bad:
        U32.pack_into(x,4,0x7f800000)
        if shape.m >= 2 and shape.flags & RMS:
            F32.pack_into(x,512+4,2**80)
        if shape.m >= 3 and shape.flags & ADD:
            U32.pack_into(x,1024+4,0x7f7fffff)
            U32.pack_into(r,1024+4,0x7f7fffff)
    return bytes(x),bytes(r)


def tiny_addends(shape):
    x,skip = map(bytearray,fixtures(shape))
    cases = ((0x00000001,0),(0x80000001,0x80000000),(0,0x80000000),
             (0x007fffff,1),(0x007fffff,0x007fffff),(0x00800000,0x807fffff),
             (0x00ffffff,0x80800000),(0x0c000000,0x8bffffff),(0x80000002,1),
             (0x3f800000,0x807fffff),(0x3f800000,0x007fffff),(0x00ffffff,2),
             (0x00000001,0x3e000000),(0x007ffffe,6),(0x007ffffd,6))
    for r in range(shape.m):
        for i in range(shape.width):
            left,right = cases[(i+3*r)%len(cases)]
            off = (r*128+i)*4
            U32.pack_into(x,off,left)
            U32.pack_into(skip,off,right)
    return bytes(x),bytes(skip)


def replay(code, kind, shape, bases):
    validate_addresses(shape,bases)
    summaries = []
    profiles = [("regular",fixtures(shape)),("poison",fixtures(shape,True))]
    if isinstance(shape,Rows) and shape.flags & ADD:
        profiles.append(("tiny-addends",tiny_addends(shape)))
    for profile,inputs in profiles:
        memory = Memory(shape,bases,inputs)
        count = 0
        for cluster in range(CLUSTERS):
            for lane in range(CORES):
                actual = walk(code,FRAME[kind],shape.scalars,bases,cluster,lane,memory)
                want = expected(shape,bases,lane*CLUSTERS+cluster)
                require(actual == want,f"row DMA schedule differs for {shape.scalars}, cluster {cluster}, lane {lane}: {actual} != {want}")
                count += len(actual)
        require(len(memory.written)*4 == sum(map(len,memory.outputs.values())),"row output is not completely written")
        output = tuple(map(bytes,memory.outputs.values()))
        for got,wanted in zip(output,reference(shape,*inputs),strict=True):
            first = next((i for i,(a,b) in enumerate(zip(got,wanted,strict=True)) if a != b),None)
            require(first is None,f"row reference byte differs at {first}, {shape.scalars}, fixture={profile}")
        summaries.append(dict(profile=profile,dma_events=count,outputs_sha256=[digest(blob) for blob in output]))
    return dict(shape=shape.scalars,spans=shape.spans,fixtures=summaries)


def verify(root, kind, shapes):
    raw,code,admission = linked(Path(root),kind)
    runs = []
    bases = BASES[:5 if kind == "rows" else 2]
    for shape in shapes:
        shape = physical(shape,kind)
        runs.append(replay(code,kind,shape,bases))
        memory = Memory(shape,bases,fixtures(shape))
        require(not walk(code,FRAME[kind],shape.scalars,bases,0,0,memory,cores=8),"row invalid core geometry launches DMA")
        invalid = (0,*shape.scalars[1:])
        require(not walk(code,FRAME[kind],invalid,bases,0,0,memory),"row invalid shape launches DMA")
        if kind == "strided":
            invalid = (*shape.scalars[:4],0)
            require(not walk(code,FRAME[kind],invalid,bases,0,0,memory),"zero stride launches DMA")
            if shape.count > 1:
                invalid = (*shape.scalars[:4],32)
                require(not walk(code,FRAME[kind],invalid,bases,0,0,memory),"final selected row outside input launches DMA")
        crossing = (0x1ffffffc0,*bases[1:])
        require(not walk(code,FRAME[kind],shape.scalars,crossing,0,0,memory),"row crossing 4 GiB launches DMA")
    require(runs,"at least one row shape required")
    return dict(kind=kind,symbol=SYMBOLS[kind],image_sha256=admission.image_sha256,image_bytes=len(raw),
                registration_bytes=(len(raw)+63)&~63,local_frame_bytes=FRAME[kind],runs=runs)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--kind",required=True,choices=SYMBOLS)
    parser.add_argument("--shape",action="append",type=int,nargs="+",required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.root,args.kind,args.shape),indent=2))


if __name__ == "__main__":
    main()
