# SPDX-License-Identifier: Apache-2.0
"""Replay the unchanged dense flow with one separately-rounded scale-add."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from tensor.kl1_flow9.proof import LANE_DELAY, MAC_MASK, MAC_OPCODE, ONE, SELECTOR_MASK, dma_span, walk
from tensor.kl1_isa8.admission import admit_linked, decode, require
from tensor.kl1_stream16.proof import BASES, BRANCHES, PRODUCT_KNOWN, digest

from . import contract, proof


FORMATS = ("bin", "elf", "ll", "asm")
M28 = ((28, 512, 64, 512), (28, 2048, 64, 2048), (28, 6144, 64, 6144), (28, 2048, 192, 2048))


def linked(directory, image_pin):
    a, b = directory / "a", directory / "b"
    require(a.is_dir() and b.is_dir() and not a.samefile(b), "dense scale-add independent builds")
    require(all(not (a / f"product.{ext}").samefile(b / f"product.{ext}") for ext in FORMATS),
            "dense scale-add shared artifact")
    files = []
    for side in (a, b):
        data = {ext: (side / f"product.{ext}").read_bytes() for ext in FORMATS}
        banner = f"/out/{side.name}/product.elf:".encode()
        require(data["asm"].count(banner) == 1, "dense scale-add disassembler banner")
        data["asm"] = data["asm"].replace(banner, b"/out/a/product.elf:")
        files.append(data)
    data, other = files
    require(data == other and digest(data["bin"]) == image_pin, "dense scale-add image identity")
    require(b"@k2rt_hpc_dense_scaleadd_product(i8 addrspace(1)*" in data["ll"], "dense scale-add typed entry")
    listing = data["asm"].decode("ascii")
    admit_linked(data["elf"], listing, image=data["bin"], engine="sdnn")
    code = {}
    for pc, insn in decode(data["bin"], listing, section="KERNEL").items():
        op = insn["op"]
        word = int.from_bytes(bytes.fromhex(insn["bytes"]), "little")
        args = insn["operands"].partition("<")[0].strip()
        fields = tuple(arg.strip() for arg in args.split(",")) if args else ()
        require(op in PRODUCT_KNOWN | {"nor"} and MAC_OPCODE.get(word & MAC_MASK) ==
                (op if op in MAC_OPCODE.values() else None), f"dense scale-add instruction {pc:#x} {op}")
        if op in ("mm", "mm_cfg"):
            mode = (word & SELECTOR_MASK) >> 6
            require(mode == int(fields[-1], 0) and mode in ((16,) if op == "mm" else (0, 1, 2)), "dense scale-add MAC W8")
        if op == "nor":
            require(word & 0xfc0007ff == 6, "dense scale-add NOR encoding")
        code[pc] = op, fields
    op, fields = code[12]
    require(op == "addi" and fields[:2] == ("sp", "sp"), "dense scale-add frame entry")
    frame = -int(fields[2], 0)
    require(0 < frame <= 2048 and frame % 64 == 0, "dense scale-add LM bound")
    for pc, (op, fields) in code.items():
        if op in BRANCHES or op == "j":
            dest = pc + int(fields[-1], 0)
            require(dest >= 4 and dest in code, "dense scale-add bad branch")
    return data, code, frame


def ew_events(shape):
    m, n, groups, _ = shape
    rows, slices, k32 = contract.geometry(m, groups)
    chunks = 32 // k32
    units = n // 128 * chunks
    acc, zero = 153600, 169984
    for _ in range(slices):
        for step in range(units + 5):
            yield "sync", ()
            unit = step - LANE_DELAY[5]
            if not 0 <= unit < units:
                continue
            chunk = unit % chunks
            scale, product = 131072 + unit % 3 * 2048, (unit & 1) * 65536
            for value, selector in ((0, 10), (0, 0), (16, 1), (rows, 2)):
                yield 3, "ew_cfg", (value, 0, 0, selector)
            for group in range(k32):
                first = chunk == group == 0
                for half in range(2):
                    layer = half * rows * 64
                    factor = scale + group * 128 + half * 64
                    dot = product + group * 128 * rows + layer
                    to = acc + layer
                    yield 3, "ewcoeff_cfg", (0 if first else ONE, factor, ONE if first else 0, 2)
                    if first:
                        yield 3, "dsmul", (to, dot, zero, 1)
                    else:
                        yield 3, "dsmadd", (to, to, dot, 1)
            if chunk == chunks-1:
                yield 3, "ew_cfg", (rows, 0, 0, 2)
                yield 3, "ewcoeff_cfg", (ONE, 0, 0, 0)
                for half in range(2):
                    offset = half * rows * 64
                    yield 3, "dsmadd", (offset, acc + offset, acc + offset, 0)
        yield "sync", ()


def product(code, frame, shape):
    m, n, groups, _ = shape
    _, slices, _ = contract.geometry(m, groups)
    bases = BASES[:4]
    for base, size in zip(bases, contract.product_spans(shape[:3]), strict=True):
        dma_span(base, size)
    events = Counter()
    for cluster in range(4):
        for lane in range(8):
            actual = walk(code, frame, shape[:3], bases, cluster, lane, scalar=proof.PRODUCT_SCALAR, branch=BRANCHES)
            expected = ew_events(shape) if lane == 5 else proof.product_events(shape, bases, cluster, lane)
            for i, (a, e) in enumerate(zip(actual, expected, strict=True)):
                require(a == e, f"dense scale-add {shape} role {lane} event {i} {a} != {e}")
                events[a[1] if type(a[0]) is int else a[0]] += 1
    tiles = n // 32 * slices
    require(events["mm"] == n // 32 * groups and events["l2_mov_2d_cfg"] == tiles
            and events["dsmul"] == tiles * 2 and events["dsmadd"] == tiles * 64, "dense scale-add stage counts")
    return dict(events)


def admit(directory, baseline, image_pin, shapes=M28):
    data, code, frame = linked(directory, image_pin)
    finish, finish_code, finish_frame = proof.linked(baseline, "finish")
    witnesses = [dict(shape=list(shape), product=product(code, frame, shape),
                      finish=proof.prove_finish(finish_code, finish_frame, shape)) for shape in shapes]
    return dict(schema="k2rt.hpc.dense.scale-add.proof.v1", images={"product": {key: digest(raw) for key, raw in data.items()},
                  "finish": {key: digest(raw) for key, raw in finish.items()}}, cases=witnesses, frame=frame,
                source=digest(Path(__file__).with_name("product_scaleadd.xpu").read_bytes()),
                rejected=proof.prove_rejections(code, frame, finish_code, finish_frame))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("pin")
    args = cli.parse_args()
    print(json.dumps(admit(args.build, args.baseline, args.pin), indent=2))
