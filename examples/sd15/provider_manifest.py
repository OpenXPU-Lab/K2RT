#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Convert independently rebuilt external W53 images to reviewed host metadata."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from struct import Struct
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tensor.kl1_isa8.admission import _kernel, _sections, require, require_kl1_words, require_nonretired_image


SYMBOL = Struct("<IIIBBH")
ROLE_ORDER = ("resident", "reverse", "full", "cross", "geglu")
LEAVES = ("bin", "entry", "linked.elf")


def stamp(data):
    return sha256(data).hexdigest()


def check_symbol(elf, rows, entry, expected):
    names = [name for name, _ in rows]
    _, sym = rows[names.index(b".symtab")]
    require(sym[9] == SYMBOL.size and sym[5] % SYMBOL.size == 0 and sym[6] < len(rows),
            "W53 ELF symbol table")
    names_section = rows[sym[6]][1]
    require(names_section[1] == 3, "W53 ELF symbol names")
    strings = elf[names_section[4]:names_section[4]+names_section[5]]
    index = names.index(b"KERNEL")
    _, kernel = rows[index]
    matches = []
    for name, address, count, info, _, section in SYMBOL.iter_unpack(elf[sym[4]:sym[4]+sym[5]]):
        if section != index or info & 15 != 2 or strings[name:].split(b"\0", 1)[0] != entry:
            continue
        require(kernel[3] <= address < kernel[3] + kernel[5] and 0 < count <= kernel[3]+kernel[5]-address,
                "W53 symbol extent")
        matches.append(address - kernel[3])
    require(matches == [expected], "W53 function symbol or offset")


def check_images(a, b):
    pins = json.loads(Path(__file__).with_name("provider_images.json").read_bytes())
    require(tuple(row["role"] for row in pins) == ROLE_ORDER, "W53 role inventory")
    for row in pins:
        files = {}
        for suffix in LEAVES:
            name = row["stem"] + "." + suffix
            raw = (a / name).read_bytes()
            require(raw == (b / name).read_bytes() and stamp(raw) == row["pins"][suffix],
                    "W53 independent build or identity mismatch " + name)
            files[suffix] = raw
        payload, elf = files["bin"], files["linked.elf"]
        entry = files["entry"].rstrip(b"\n")
        require(re.fullmatch(rb"[a-zA-Z0-9_]+", entry) is not None and entry.decode() == row["entry"],
                "W53 ABI entry")
        require(row["pc"] == 0, "W53 KL1 initial PC")
        sections = _sections(elf)
        require(_kernel(elf, sections) == payload and not any(s[1] in (4, 9) and s[5] for _, s in sections),
                "W53 executable image differs or has relocations")
        require_kl1_words(payload)
        require_nonretired_image(payload)
        check_symbol(elf, sections, entry, row["symbol_pc"])
        extent = ((len(payload) + 255) & ~255) + 256
        require(0 < extent <= 16384 and extent == row["extent"]
                and stamp(payload.ljust(extent, b"\0")) == row["extent_sha"], "W53 padded upload identity")
    return pins


def header(rows):
    table = "\n".join(
        f'    {{"{r["role"]}", "{r["entry"]}", {r["pc"]}, {r["extent"]}, "{r["extent_sha"]}"}},'
        for r in rows
    )
    return ('// Generated metadata for externally reviewed W53 images.\n#pragma once\n'
            '#include "provider_admission.h"\n\nnamespace w53 {\n'
            'inline constexpr std::array<ReviewedImage, 5> reviewed_images{{\n' + table + '\n}};\n}\n')


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("reviewed", type=Path)
    cli.add_argument("independent_build", type=Path)
    args = cli.parse_args()
    require(args.reviewed.resolve() != args.independent_build.resolve(), "two distinct W53 build directories required")
    print(header(check_images(args.reviewed, args.independent_build)), end="")


if __name__ == "__main__":
    main()
