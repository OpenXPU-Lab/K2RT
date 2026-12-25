# SPDX-License-Identifier: Apache-2.0
"""Replay every CL worker's linked M28 pack and verify the complete output."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from types import SimpleNamespace

from tensor import kl1_rows12
from tensor.kl1_hpc_exact.contract import fixture as exact_fixture
from tensor.kl1_hpc_four.proof import PACK_HEADER_PIN
from tensor.kl1_isa8.admission import admit_linked, decode, require
from tensor.kl1_rows12.proof import DMA, FP32, KNOWN, Memory, walk
from tensor.kl1_stream16.proof import BASES, BRANCHES

from .contract import packed_reference
from .pack28 import GROUPS, PACK, TOKENS, pack_spans


BASIS = BASES[:3]
SOURCE = Path(__file__).with_name("pack28.xpu")
FORMATS = ("bin", "elf", "ll", "asm")


def digest(blob):
    return sha256(blob).hexdigest()


def linked(directory):
    a, b = directory / "a", directory / "b"
    require(a.is_dir() and b.is_dir() and not a.samefile(b), "M28 independent builds")
    require(all(not (a / f"pack.{ext}").samefile(b / f"pack.{ext}") for ext in FORMATS),
            "M28 build artifacts are shared files")
    require(any((Path(root) / "common.h").is_file()
                and digest((Path(root) / "common.h").read_bytes()) == PACK_HEADER_PIN
                for root in kl1_rows12.__path__), "M28 scalar header identity")
    builds = []
    for side in (a, b):
        data = {ext: (side / f"pack.{ext}").read_bytes() for ext in FORMATS}
        banner = f"/out/{side.name}/pack.elf:".encode()
        require(data["asm"].count(banner) == 1, "M28 disassembler banner")
        data["asm"] = data["asm"].replace(banner, b"/out/a/pack.elf:")
        builds.append(data)
    raw, other = builds
    require(raw == other, "M28 linked builds differ")

    ir = raw["ll"].decode("ascii")
    signature = re.search(rf"define dso_local xpu_kernel void @{PACK.symbol}\(([^\n]+)\) local_", ir)
    require(signature and [field.rsplit(" ", 1)[0] for field in signature[1].split(", ")]
            == ["i32 addrspace(1)*"] * 3 + ["i32"], "M28 linked ABI")
    require('target triple = "xpu-baidu-none-gnu"' in ir and '"unsafe-fp-math"="false"' in ir
            and not re.search(r"\b(?:fadd|fsub|fmul) fast\b|@llvm\.f(?:ma|muladd)", ir), "M28 native RNE")
    frame_line = re.search(rb"(?m)^\s*0*c:\s.*?\baddi\s+sp,\s*sp,\s*(-\d+)\s*$", raw["asm"])
    require(frame_line, "M28 scalar frame setup")
    frame = -int(frame_line[1])
    require(4096 + 128 + 64 <= frame <= 8192 and frame % 64 == 0, "M28 scalar LM frame")
    assembly = raw["asm"].decode("ascii")
    admit_linked(raw["elf"], assembly, image=raw["bin"], engine="cl")
    code = {}
    fp32 = 0
    for pc, row in decode(raw["bin"], assembly, section="KERNEL").items():
        op = row["op"]
        word = int.from_bytes(bytes.fromhex(row["bytes"]), "little")
        require(op in KNOWN or op == "muli", f"M28 unreviewed CL instruction {pc:#x} {op}")
        require(DMA.get(word & 0xfc000000) == (op if op in DMA.values() else None), "M28 raw DMA opcode")
        operands = row["operands"].partition("<")[0].strip()
        args = tuple(field.strip() for field in operands.split(",")) if operands else ()
        code[pc] = op, args
        if op in FP32:
            require(op == "add_s" and word & 0xfc0007ff == FP32[op][0], "M28 native scalar addition opcode")
            fp32 += 1
        if op == "mfence":
            require(word == 0xfc000002, "M28 raw fence opcode")
        if op == "cfg_haddr":
            require(word & 0xfc00003f == 0xfc000006, "M28 raw aperture opcode")
        if op == "muli":
            require(word & 0xfc000000 == 0x18000000 and int(args[-1], 0) == word & 0xffff < 0x8000,
                    "M28 raw nonnegative scalar immediate multiply")
            # The row walker evaluates the same product and accepts literals.
            code[pc] = "mul", args
    require(code[0] == ("j", ("4",)) and code[12] == ("addi", ("sp", "sp", str(-frame))), "M28 CL entry")
    for pc, (op, args) in code.items():
        if op in BRANCHES or op == "j":
            target = pc + int(args[-1], 0)
            require(target >= 4 and target in code, "M28 branch escapes CL image")
    require(fp32 == 12, "M28 expected four scalar additions per digit")
    return code, frame, dict(source=digest(SOURCE.read_bytes()), header=PACK_HEADER_PIN, frame=frame,
                             instructions=len(code), fp32_additions=fp32, images={k: digest(v) for k, v in raw.items()})


def schedule(groups, worker):
    stripe, token = divmod(worker, 32)
    slices = groups // 32
    if not stripe:
        tail = BASIS[1] + groups * 4096 + token * 256
        yield "s_lm2gm", tail, 128
        yield "s_lm2gm", tail + 128, 128
    for slice_id in range(stripe, slices, 2):
        if token < TOKENS:
            index = token * slices + slice_id
            yield "l_gm2lm", BASIS[0] + index * 4096, 4096
            yield "s_lm2gm", BASIS[2] + index * 64, 64
        for group in range(slice_id * 32, (slice_id + 1) * 32):
            yield "s_lm2gm", BASIS[1] + group * 4096 + token * 128, 128


def replay(code, frame, groups, payload):
    spans = pack_spans((groups,))
    expected = packed_reference(payload, TOKENS, groups)
    memory = Memory(SimpleNamespace(spans=spans), BASIS, (payload,))
    reads = stores = 0
    for worker in range(64):
        moves = walk(code, frame, (groups,), BASIS, worker % 4, worker // 4, memory)
        require(moves == list(schedule(groups, worker)), f"M28 worker {worker} unexpected DMA")
        for op, _, size in moves:
            if op == "l_gm2lm":
                reads += size
            else:
                stores += size
    require(reads == spans[0] and stores == len(memory.written) * 4 == sum(spans[1:]), "M28 DMA coverage")
    require(tuple(map(bytes, memory.outputs.values())) == expected, "M28 code or metadata differs from T4 oracle")
    return dict(groups=groups, input=digest(payload), outputs=list(map(digest, expected)), views=list(spans),
                gm_reads=reads, gm_writes=stores, live_read_workers=56, logical_slices=28 * (groups // 32))


def reject(code, frame):
    valid = 64
    spans = pack_spans((valid,))
    cases = [(bad, BASIS, 4, 16) for bad in (0, 32, 63, 65, 96, 128, 191, 193, 224, 0xffffffff)]
    cases += [(valid, BASIS, cl, cores) for cl, cores in ((3, 16), (4, 8), (4, 17), (5, 16))]
    for i in range(3):
        for bad in (0, 1 << 36, 0x1ffffffc0, 0x100000041):
            cases.append((valid, (*BASIS[:i], bad, *BASIS[i + 1:]), 4, 16))
    for groups, bases, clusters, cores in cases:
        memory = Memory(SimpleNamespace(spans=spans), bases, (bytes(spans[0]),))
        for cluster in range(clusters):
            for lane in range(cores):
                require(not walk(code, frame, (groups,), bases, cluster, lane, memory, clusters=clusters, cores=cores),
                        "M28 malformed launch issued DMA")
    return len(cases)


def sentinels(groups):
    slices = groups // 32
    cases = [exact_fixture(label, 4, groups) for label in ("ties", "rails", "invalid")]
    blocks = []
    for token in range(TOKENS):
        for stripe in range(slices):
            index = (token % 4) * slices + stripe
            data = cases[(token + stripe // 2 + stripe % 2) % len(cases)][index * 4096:(index + 1) * 4096]
            rotate = ((token * 31 + stripe * 97) % 1024) * 4
            blocks.append(data[rotate:] + data[:rotate])
    return b"".join(blocks)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path)
    cli.add_argument("--x", action="append", nargs=2, metavar=("GROUPS", "FP32"), default=[])
    args = cli.parse_args()
    code, frame, identity = linked(args.build)
    fixtures = {int(g): Path(p) for g, p in args.x}
    require(len(fixtures) == len(args.x) and set(fixtures).issubset(GROUPS), "M28 proof fixture shape")
    rows = [dict(kind="mixed-rne-boundaries", **replay(code, frame, g, sentinels(g))) for g in GROUPS]
    rows.extend(dict(kind="external-pinned", **replay(code, frame, g, p.read_bytes())) for g, p in fixtures.items())
    print(json.dumps(dict(schema="k2rt.hpc.dense.pack28.proof.v1", **identity,
                          rejected=reject(code, frame), cases=rows), indent=2))
