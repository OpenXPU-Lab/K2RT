#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check linked device images, apply pinned zero padding, and derive two ROMs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path


def pinned(data, size, checksum, label):
    if len(data) != size or sha256(data).hexdigest() != checksum:
        raise ValueError(f"length or SHA-256 mismatch: {label}")
    return data


def iq2_rom(grid):
    levels = (8, 25, 43)
    result = bytearray()
    for code in grid:
        for shift in range(0, 8, 2):
            value = (code >> shift) & 3
            if value > 2:
                raise ValueError("invalid compact IQ2_S grid code")
            result.append(levels[value])
    return bytes(result) + sign_planes()


def sign_planes():
    return bytes(255 if (i // 4) & (1 << (i % 4)) else 0 for i in range(64))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--linked", type=Path, required=True)
    p.add_argument("--iq2-grid", type=Path, required=True)
    p.add_argument("--xxs-grid", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    manifest = Path(__file__).resolve().parents[1] / "deployment/pure-layers42.json"
    contract = json.loads(pinned(manifest.read_bytes(), manifest.stat().st_size,
        "6dee46c210b861b523c25a81eac443148760f166008bfe60528917cf5d35e0fd", "kernel manifest"))
    iq2 = pinned(a.iq2_grid.read_bytes(), 2048,
                 "e6e75e121b65e8afa5c1f92b71463cfbe217b83893f438acde22fd5db06a43f7", "compact IQ2_S grid")
    xxs = pinned(a.xxs_grid.read_bytes(), 1152,
                 "d162161b1296bf0c2576e36ba1ad6818aebc2d6965fad66c432068375f471495", "IQ3_XXS grid and sign table")
    roms = {"iq2s": iq2_rom(iq2), "xxs": xxs + sign_planes()}
    result = {}
    for item in contract["images"]:
        name = item["file"]
        elf_name = name.removesuffix(".bin") + ".elf"
        elf = (a.linked / elf_name).read_bytes()
        if not elf.startswith(b"\x7fELF"):
            raise ValueError(f"ELF missing: {elf_name}")
        result[elf_name] = pinned(elf, len(elf), item["elf_sha256"], elf_name)
        raw = pinned((a.linked / name).read_bytes(), item["raw_bytes"], item["raw_sha256"], name)
        result[name] = pinned(raw + bytes(item["loader_bytes"] - len(raw)), item["loader_bytes"],
                              item["loader_sha256"], name)
    for item in contract["roms"]:
        name = item["file"]
        result[name] = pinned(roms[item["mode"]], item["bytes"], item["sha256"], name)
    a.out.mkdir()
    for name, data in sorted(result.items()):
        with (a.out / name).open("xb") as f:
            f.write(data)


if __name__ == "__main__":
    main()
