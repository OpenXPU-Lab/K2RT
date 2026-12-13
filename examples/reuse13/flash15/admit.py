# SPDX-License-Identifier: Apache-2.0
"""Admit the layout adapters by checking sealed ELFs and replaying decoded LM/GM operations."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from struct import pack
from types import SimpleNamespace

from examples.reuse13.flash15.graph import KEYS, MATRIX, PACK, SPLIT, TOKENS
from examples.reuse13.flash14 import require
from tensor.kl1_bridge11.proof import DMA
from tensor.kl1_isa8.admission import admit_files, decode
from tensor.kl1_rows12.proof import KNOWN, MEMORY, Memory, walk

from .oracle import layout, split


PINS = {
    "pack": ("44988a4e8edb2e831149f25cfc429253e1e14d1d85fc97ab66f9ccfe0c232c3b",
             "c7663176cc70955b9cbd2363e3186a44581a6264cbd5f546a92b9d99f0dad251",
             "92fa127a254205ce4c487447637ccd5f72a9684b72291d92e5252251ed3718e2"),
    "split": ("d9145c377d9bc9b0c953a6c30461a486b293b4e358b0f3304e6610e09dd87ff1",
              "e7551ca0e5a389ccd10e9ba99bdad1efeea7113b2547a92b69fdad747f5dc825",
              "f3351efe5ce8240f6e5b5f2d79bc92e7c9f3f31053d1210717ee6544fe7bae93"),
}


def instructions(raw, listing, frame=512):
    code = {}
    for pc, data in decode(raw, listing, section="KERNEL").items():
        op = data["op"]
        word = int.from_bytes(bytes.fromhex(data["bytes"]), "little")
        require(op in KNOWN and DMA.get(word & 0xfc000000) == (op if op in MEMORY else None),
                f"Flash15 layout opcode at {pc:#x}")
        args = data["operands"].partition("<")[0].strip()
        code[pc] = op, tuple(field.strip() for field in args.split(",")) if args else ()
    require(code[12] == ("addi", ("sp", "sp", str(-frame))), "Flash15 static LM frame")
    return code


def replay(code, sp, inputs, expected, scalars, frame=512):
    bases = tuple(0x100010000 + (i << 32) + i * 4096 for i in range(len(sp)))
    mem = Memory(SimpleNamespace(spans=sp), bases, inputs)
    for cluster in range(4):
        for core in range(16):
            walk(code, frame, scalars, bases, cluster, core, mem)
    require(len(mem.written) * 4 == sum(map(len, expected)), "Flash15 layout leaves undefined bytes")
    require(tuple(map(bytes, mem.outputs.values())) == expected, "Flash15 layout fails CPU oracle")


def admit(build):
    require(not (build / "a").samefile(build / "b"), "Flash15 layout requires independently built directories")
    fixture = (0.0, -0.0, 2.0 ** -25, -3.0 * 2.0 ** -25, 2.0 ** -14, 1.0 + 2.0 ** -11,
               1.0 + 3.0 * 2.0 ** -11, -65504.0, 65504.0)
    parts = tuple(pack(f"<{MATRIX // 4}f", *(fixture[i % len(fixture)] if i % 23 else (i * m % 255 - 127) / 128
                                              for i in range(MATRIX // 4))) for m in (13, 31))
    admitted = {}
    for name in PINS:
        copies = []
        for side in ("a", "b"):
            stem = build / side / name
            path = stem.with_suffix(".bin")
            listing = stem.with_suffix(".asm")
            identity = admit_files(stem.with_suffix(".elf"), listing, image=path, engine="cl")
            ir = stem.with_suffix(".ll").read_bytes()
            require((identity.image_sha256, identity.elf_sha256, sha256(ir).hexdigest()) == PINS[name],
                    f"Flash15 layout identity {name}")
            raw = path.read_bytes()
            require(sha256(raw).hexdigest() == identity.image_sha256, "Flash15 layout changed after admission")
            copies.append((raw, instructions(raw, listing.read_text("ascii"))))
        require(copies[0] == copies[1], "Flash15 layout dual builds differ")
        raw, code = copies[0]
        if name == "pack":
            for rows in (TOKENS, KEYS):
                replay(code, PACK.pointer_spans((rows,)), parts, layout(parts, rows), (rows,))
        else:
            sample = bytes((i ^ (i >> 3)) % 256 for i in range(2 * MATRIX))
            replay(code, SPLIT.pointer_spans(()), (sample,), split(sample), ())
        admitted[name + ".bin"] = raw
    return admitted


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path)
    cli.add_argument("output", type=Path, nargs="?")
    args = cli.parse_args()
    images = admit(args.build)
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        for name, blob in images.items():
            with (args.output / name).open("xb") as out:
                out.write(blob)
    for name, blob in images.items():
        print(name, sha256(blob).hexdigest())
