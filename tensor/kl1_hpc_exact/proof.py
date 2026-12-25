# SPDX-License-Identifier: Apache-2.0
"""Replay this exact pair of linked binaries, including the physical scalar DMA sequence."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import json

from tensor import kl1_rows12
from tensor.kl1_hpc_four.proof import decode_program, PACK_HEADER_PIN
from tensor.kl1_isa8.admission import require
from tensor.kl1_rows12.proof import Memory, walk, FP32
from tensor.kl1_stream16.proof import BASES
from .contract import fixture, pack_spans, packed_reference

SOURCE = "2c6ae9cd867b2941600969783f25f4e6f1243731a8f004b781d9e47fdf442982"
PINS = {"bin": "f83abea1ad194fc010f0b7c1ecc2c29a7252c67e9fbf9c64ed078c16c6b0ed97",
        "ll": "f261d60b6cf1495c3c4e769a5d9462c9ef3d01f308ed1361fbd227f7e690d7c9",
        "asm": "553c6e3a5ff8425feda13c255b29deef0d1a574d560309e3ffb39fd29b081b6b",
        "elf": "89516e6a575ed4460d81ee54ee636181489b02d1e56b7ff943bd0cc7367f6f61"}
FRAME = 4352


def digest(blob):
    return sha256(blob).hexdigest()


def linked(directory):
    require(not (directory / "a").samefile(directory / "b"), "independent builds required")
    require(digest(Path(__file__).with_name("exact.xpu").read_bytes()) == SOURCE, "source identity")
    require(any((Path(root) / "common.h").is_file()
                and digest((Path(root) / "common.h").read_bytes()) == PACK_HEADER_PIN
                for root in kl1_rows12.__path__), "header identity")
    builds = []
    for side in ("a", "b"):
        a = {key: (directory / side / ("pack." + key)).read_bytes() for key in PINS}
        banner = f"/out/{side}/pack.elf:".encode()
        require(a["asm"].count(banner) == 1, "disassembly identity")
        a["asm"] = a["asm"].replace(banner, b"/out/a/pack.elf:")
        require({k: digest(b) for k, b in a.items()} == PINS, "unreviewed activation image")
        code, frame = decode_program(a, "pack", FRAME)
        require(len(code) == 888 and frame == FRAME, "unexpected scalar frame or instruction count")
        checked = 0
        for pc, (op, _) in code.items():
            if op in FP32:
                word = int.from_bytes(a["bin"][pc:pc+4], "little")
                require(op == "add_s" and word & 0xfc00003f == FP32[op][0], "unexpected scalar FP32 encoding")
                checked += 1
        require(checked == 12, "expected four unrolled lanes per digit")
        builds.append(a)
    require(builds[0] == builds[1], "non-identical builds")
    return code


def schedule(scalars, worker):
    m, groups, shift = scalars
    parts = 1 << shift
    slices = groups // 32
    if worker >= m * slices * parts:
        return
    pair, part = divmod(worker, parts)
    stripe, token = divmod(pair, m)
    index = token * slices + stripe
    yield "l_gm2lm", BASES[0] + index * 4096, 4096
    if not part:
        yield "s_lm2gm", BASES[2] + index * 64, 64
    for g in range(part, 32, parts):
        group = stripe * 32 + g
        start = BASES[1] + group * m * 128
        yield "s_lm2gm", start + token * 128, 128
        if token == 0 and group == groups - 1:
            for j in range(m * 128, 1024, 64):
                yield "s_lm2gm", start + j, 64


def replay(code, scalars, payload):
    m, g, shift = scalars
    spans = pack_spans(scalars)
    expected = packed_reference(payload, m, g)
    memory = Memory(SimpleNamespace(spans=spans), BASES[:3], (payload,))
    reads = stores = active = 0
    for worker in range(64):
        trace = walk(code, FRAME, scalars, BASES[:3], worker % 4, worker // 4, memory)
        require(trace == list(schedule(scalars, worker)), f"unexpected transfer sequence for worker {worker}")
        active += bool(trace)
        for name, _, size in trace:
            if name == "l_gm2lm":
                reads += size
            else:
                stores += size
    require(stores == len(memory.written) * 4 == sum(spans[1:]) and reads == spans[0] << shift,
            "missing output or unexpected DMA budget")
    require(tuple(map(bytes, memory.outputs.values())) == expected, "linked encoding differs from integer reference")
    return dict(scalars=list(scalars), inputs=digest(payload), outputs=list(map(digest, expected)),
                workers=active, gm_reads=reads, gm_writes=stores)


def reject(code):
    valid = (4, 64, 3)
    spans = pack_spans(valid)
    cases = [(s, BASES[:3], 4, 16) for s in
             ((0, 32, 0), (2, 32, 0), (1, 0, 0), (4, 193, 1), (4, 63, 0), (1, 32, 6),
              (1, 32, 32), (4, 64, 4), (4, 192, 2), (0xffffffff, 32, 0), (1, 0xffffffff, 0))]
    for clusters, cores in ((3, 16), (4, 8), (4, 17), (5, 16)):
        cases.append((valid, BASES[:3], clusters, cores))
    for index in range(3):
        for bad in (0, 1 << 36, 0x1ffffffc0, 0x100000041):
            cases.append((valid, (*BASES[:index], bad, *BASES[index+1:3]), 4, 16))
    for scalars, bases, clusters, cores in cases:
        memory = Memory(SimpleNamespace(spans=spans), bases, (bytes(spans[0]),))
        for cluster in range(clusters):
            for lane in range(cores):
                require(not walk(code, FRAME, scalars, bases, cluster, lane, memory, clusters=clusters, cores=cores),
                        "malformed launch issued DMA")
    return len(cases)


def verify(directory, entries):
    code = linked(directory)
    return dict(schema=1, source=SOURCE, header=PACK_HEADER_PIN, pins=PINS, frame=FRAME,
                rejected=reject(code), cases=[replay(code, s, x) for s, x in entries])


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("build", type=Path)
    p.add_argument("--shape", nargs=3, action="append", type=int)
    p.add_argument("--case", choices=("ties", "invalid", "rails"), action="append")
    a = p.parse_args()
    shapes = a.shape or [(1, 32, 0), (4, 64, 3)]
    examples = a.case or ["ties", "invalid", "rails"]
    print(json.dumps(verify(a.build, [(s, fixture(x, *s[:2])) for s in shapes for x in examples]), indent=2))
