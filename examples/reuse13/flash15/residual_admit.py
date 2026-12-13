# SPDX-License-Identifier: Apache-2.0
"""Statically admit the two paired-activation adapters and replay their decoded data movement."""

from argparse import ArgumentParser
from hashlib import sha256
from itertools import cycle, islice
from pathlib import Path
from struct import pack

from compiler.v04.packed_residual15 import combine, encode, merge_spans, pack_spans, tiles
from examples.reuse13.flash14 import require
from tensor.kl1_isa8.admission import admit_files

from .admit import instructions, replay
from .residual_pins import IMAGE_PINS


PINS = {
    "residual_pack": (
        IMAGE_PINS["residual_pack"],
        "c2f5b460a0a80cb5cc89069f888c8fe155c86a601cd80f76a7da11dadfd6acd2",
        "08f5e91e459d66a52c87eaf4a74188e52ae9d2ec7087b6eb0259b43547b4ffd1",
        384,
    ),
    "residual_merge": (
        IMAGE_PINS["residual_merge"],
        "7d5d84341790e2a91d5e9ef94a69020d2a50547b12b3b212816ac4ec05a0bc05",
        "862d766d32418136f70c379ac481393b3131ac0f7c638136f091bc3453840073",
        256,
    ),
}
PACK_PARAMETERS = ((1, 1024, 1056), (3, 256, 320), (4, 128, 128), (16, 32, 64))
MERGE_PARAMETERS = ((1, 128, 0), (4, 128, 5), (9, 384, 16))


def prove_pack(code, frame):
    edge = (0, -0.0, .5, -.5, .25, -.25, .5 + 2**-8, 127.5, -127.75, 1e-12)
    for m, k, stride in PACK_PARAMETERS:
        steps = tuple(tuple(v * 2 ** (r % 7 - 4) for v in islice(cycle(edge), k)) for r in range(m))
        rows = tuple(pack(f"<{k}f", *step) for step in steps)
        padding = pack("<I", 0x7fc00000) * (stride - k)
        raw = padding.join(rows)
        logical = b"".join(rows)
        tile, = tiles(logical, m, k, 16)
        data = encode(logical, m, k)
        meta = b"".join(pack("<i", exp).ljust(64, b"\0") for exp in data.exponents)
        args = m, k, stride
        replay(code, pack_spans(args), (raw,), (tile.activations.tiles[0].x, meta), args, frame)
    args = 1, 32, 32
    spans = pack_spans(args)
    for profile in (pack("<f", float("inf")), pack("<f", float("nan")), pack("<f", 2.0 ** -120)):
        meta = pack("<II", 0, 1).ljust(64, b"\0")
        replay(code, spans, (profile * 32,), (bytes(spans[1]), meta), args, frame)


def prove_merge(code, frame):
    for m, n, bias in MERGE_PARAMETERS:
        high = tuple(((i * 11) % 219 - 109) / 64 for i in range(m * n))
        low = tuple(((i * 37) % 313 - 156) / 64 for i in range(m * n))
        payload, out, metadata = [], [], []
        for row in range(m):
            exp = row % 7 - 4
            a, b = high[row * n:(row + 1) * n], low[row * n:(row + 1) * n]
            payload.extend((*a, *b))
            out.extend(combine(x, y, exp, bias) for x, y in zip(a, b, strict=True))
            metadata.append(pack("<i", exp).ljust(64, b"\0"))
        sp = merge_spans((m, n, bias))
        replay(code, sp, (pack(f"<{len(payload)}f", *payload), b"".join(metadata)),
               (pack(f"<{len(out)}f", *out),), (m, n, bias), frame)


def admit(build):
    require(not (build / "a").samefile(build / "b"), "paired layout requires independent build directories")
    admitted = {}
    for name, (pin_bin, pin_elf, pin_ir, frame) in PINS.items():
        copies = []
        for side in ("a", "b"):
            stem = build / side / name
            raw_path, listing = stem.with_suffix(".bin"), stem.with_suffix(".asm")
            identity = admit_files(stem.with_suffix(".elf"), listing, image=raw_path, engine="cl")
            require((identity.image_sha256, identity.elf_sha256, sha256(stem.with_suffix(".ll").read_bytes()).hexdigest())
                    == (pin_bin, pin_elf, pin_ir), "paired linked image identity")
            raw = raw_path.read_bytes()
            require(sha256(raw).hexdigest() == pin_bin, "paired image changed after admission")
            copies.append((raw, instructions(raw, listing.read_text("ascii"), frame)))
        require(copies[0] == copies[1], "paired layout dual builds differ")
        raw, code = copies[0]
        (prove_pack if name == "residual_pack" else prove_merge)(code, frame)
        admitted[name + ".bin"] = raw
    return admitted


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    for name, data in admit(args.build).items():
        if args.out is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            with (args.out / name).open("xb") as output:
                output.write(data)
        print(name, sha256(data).hexdigest())
