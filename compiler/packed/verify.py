"""Cross-check LLVM and actual XtDK object words against independent scalar decoding."""
import ctypes
import hashlib
import json
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import tempfile

from compiler_ir import parse, arithmetic, validate_weights
from compile import lower

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/"tensor/packed"))
from oracle import PIN, trits, f32, project
from replay import run
from extract_image import image

if not __debug__:
    raise SystemExit("verification requires assertions")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read_program(out):
    code = (out/"kernel.bin").read_bytes()
    elf = (out/"kernel.elf").read_bytes()
    assert image(elf) == code and len(code) <= 16384
    table, = struct.unpack_from("<I", elf, 32)
    count, = struct.unpack_from("<H", elf, 48)
    for i in range(count):
        assert struct.unpack_from("<I", elf, table+i*40+4)[0] not in (4,9)
    asm = (out/"kernel.asm").read_text()
    assert "00000000 k2rt_packed:" in asm
    instructions = []
    for line in asm.splitlines():
        m = re.fullmatch(r"\s*([0-9a-f]+): ((?:[0-9a-f]{2} ){4})\s*(\w+)(?:\s+(.*))?",line)
        if not m:
            continue
        addr = int(m[1],16)
        assert addr == len(instructions)*4 and bytes.fromhex(m[2]) == code[addr+4:addr+8]
        op = m[3]
        operands = (m[4] or "").split(" <")[0].split(", ")
        if op in ("bne","beq","blt","bgt"):
            target = addr+int(operands[2])
            assert 0 <= target < len(code)-4 and target % 4 == 0 and f"+0x{target:x}>" in line
        instructions.append((op,operands))
    assert len(code) == 4+4*len(instructions) and code[:4] == bytes.fromhex("040000f0")
    assert code[-4:] == bytes.fromhex("010000fc") and instructions[-1][0] == "ret"
    assert instructions[1] == ("addi", ["sp","zero","16256"])
    assert instructions[2][0] == "addi" and instructions[2][1][:2] == ["sp","sp"]
    stack = -int(instructions[2][1][2])
    assert 0 < stack <= 16256 and stack % 64 == 0
    ops = [op for op,_ in instructions]
    assert ops.count("mul_s") == 2 and ops.count("add_s") == 1 and "fix2float" in ops
    assert [op for op in ops if op in ("cfg_haddr","l_gm2lm","s_lm2gm","mfence")] == (
        ["cfg_haddr","l_gm2lm","mfence"]*2 + ["cfg_haddr","s_lm2gm","mfence"])
    return instructions, stack


def reference(p, x, w):
    values = struct.unpack(f"<{p.k}b",x)
    gold = bytearray(2048)
    changed = dict(layout=0, first_scale=0, reversed_groups=0, fused=0)
    for row in range(32):
        scaled = []
        layout = shared = fused = total = 0.
        for g in range(p.k//128):
            at = (row*(p.k//128)+g)*p.block
            b = w[at:at+p.block]
            if p.encoding == "ptq1_0":
                q = trits(b)
            else:
                q = [((v >> s & 15)+8) % 16 - 8 for v in b[:64] for s in (0,4)]
            a = values[g*128:g*128+128]
            dot = sum(v*z for v,z in zip(q,a))
            scale, = struct.unpack_from("<e", b, p.scale)
            if not g:
                first = scale
            scaled.append(f32(dot * scale))
            total = f32(total + scaled[-1])
            layout = f32(layout + f32(sum(v*z for v,z in zip(q[::-1],a))*scale))
            shared = f32(shared + f32(dot*first))
            fused = f32(fused + dot*scale)
        rev = 0.
        for prod in reversed(scaled):
            rev = f32(rev + prod)
        for name, value in zip(changed,(layout,shared,rev,fused)):
            changed[name] += value != total
        struct.pack_into("<f", gold, 64*row, total)
    assert min(changed[k] for k in ("layout","first_scale")) > 0, changed
    if p.k == 17408:
        assert changed["reversed_groups"] > 0, changed
    return bytes(gold), changed


def synthetic(p):
    rng = random.Random(2078)
    x = bytearray(rng.randbytes(p.k))
    w = bytearray()
    for i in range(32*p.k//128):
        h = [0,1,1023,1024,31743][i%17] if i%17 < 5 else rng.randrange(0x7c00)
        w.extend(rng.randbytes(p.scale))
        w.extend(struct.pack("<H", h))
        if p.block == 68:
            w.extend(bytes(2))
    # A cancellation fixture discriminates product rounding from a fused add.
    if p.block == 68:
        x[:256] = bytes([127])*256
        for g in range(p.k//128):
            start = g*68
            w[start:start+68] = bytes(68)
        w[0:64] = bytes([0x88])*64
        w[64:66] = struct.pack("<e", 1.)
        w[68:132] = bytes([0x77])*64
        w[68] = 0x76
        w[132:134] = struct.pack("<H", 0x3c01)
    return bytes(x), bytes(w)


def host(p, out, x, w):
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp)/"arithmetic.so"
        subprocess.run(["clang", "-O2", "-Wno-override-module", "-ffp-contract=off",
                        "-shared", "-fPIC", out/"arithmetic.ll", "-o", lib], check=True)
        call = ctypes.CDLL(str(lib)).project
        call.argtypes = [ctypes.c_void_p]*3
        call.restype = None
        xb, wb = ctypes.create_string_buffer(x), ctypes.create_string_buffer(w)
        result = ctypes.create_string_buffer(2048)
        for row in range(32):
            for g in range(0, p.k//128, p.tile):
                call(ctypes.byref(xb, 128*g), ctypes.byref(wb, (row*p.k//128+g)*p.block),
                     ctypes.byref(result, 64*row))
        return result.raw


def verify(out, sample):
    p = parse((out/"source.mlir").read_text())
    plan = json.loads((out/"plan.json").read_bytes())
    files = plan.pop("sha256")
    assert p.schedule() == plan
    for name in ("source.mlir","arithmetic.ll","target.ll","transport.ll",
                 "kernel.bin","kernel.elf","kernel.asm"):
        assert files[name] == sha((out/name).read_bytes())
    assert arithmetic(p) == (out/"arithmetic.ll").read_text()
    assert lower(p, (out/"transport.ll").read_text()) == (out/"target.ll").read_text()
    prog, stack = read_program(out)
    real = p.name == "gate" and p.rows == 17408 and p.k == 5120 and p.encoding == "ptq1_0"
    if real:
        w = sample.read_bytes()
        assert sha(w) == PIN
        rng = random.Random(231205)
        x = bytes(rng.randrange(256) for _ in range(p.k))
    else:
        x, w = synthetic(p)
    validate_weights(p, w)
    gold, controls = reference(p,x,w)
    if real:
        original = project(w,x)
        assert all(gold[i*64:i*64+4] == original[i//2*64+i%2*4:i//2*64+i%2*4+4]
                   for i in range(32))
    if p.block == 68:
        assert controls["fused"] > 0, controls
    assert host(p,out,x,w) == gold
    trace = []
    bases = [0x1180002000,0x227ffffc00,0x33fffff800]
    dst = bytearray([0xa5])*2048
    for cl in range(4):
        for core in range(16):
            dma, steps = run(prog, stack, cl, core, (x,w,dst), bases)
            expected = []
            if core < 8:
                row = cl*8+core
                for g in range(0,p.k//128,p.tile):
                    start = (row*(p.k//128)+g)*p.block
                    end = start + p.tile*p.block
                    aligned = start & -64
                    expected += [[0,g*128,p.tile*128],[1,aligned,((end+63)&-64)-aligned]]
                expected.append([2,row*64,64])
            assert [d[:3] for d in dma] == expected, (cl,core,dma,expected)
            trace.append(dict(cluster=cl, core=core, steps=steps, dma=dma))
    assert bytes(dst) == gold
    result = dict(symbol=p.name, real_gate_weights=real, device=False, launch_approved=False,
                  verified_rows=32, k=p.k, stack=stack, image_bytes=4+len(prog)*4,
                  code_sha256=files["kernel.bin"], output_sha256=sha(gold),
                  host_llvm_equal=True, sequential_assembly_equal=True,
                  negative_changed_rows=controls, dma_count=sum(len(r["dma"]) for r in trace))
    print(json.dumps(result),flush=True)
    (out/"verified.json").write_text(json.dumps(dict(result, workers=trace),indent=2)+"\n")


if __name__ == "__main__":
    verify(*map(Path,sys.argv[1:]))
