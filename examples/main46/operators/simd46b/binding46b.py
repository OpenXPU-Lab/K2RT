# SPDX-License-Identifier: Apache-2.0
"""Explicit registry entries for the three admitted Q5_K projection roles."""
import csv
from hashlib import sha256
from pathlib import Path

import fold46b
import plan
import w5

MANIFEST = "fab144ff81ce3699bed71d45dc0477f01a148e4079e4dd58f82398e78f7a512c"
SPECS = {
    "w5enc": (w5.SYMBOLS["w5enc"], "cl", 16, 3),
    "w5mac": (w5.SYMBOLS["w5mac"], "sdnn", 8, 3),
    fold46b.ROLE: (fold46b.SYMBOL, "cl", 16, 4),
}


def identify(role, loader, elf):
    """Validate immutable bytes before owner binding. Return the manifest row."""
    if role not in SPECS or type(loader) is not bytes or type(elf) is not bytes:
        raise ValueError("role or immutable bytes")
    manifest = Path(__file__).with_name("images.csv").read_bytes()
    if sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError("manifest")
    rows = list(csv.DictReader(manifest.decode("ascii").splitlines()))
    if [row["role"] for row in rows] != list(SPECS):
        raise ValueError("role inventory")
    row = next(r for r in rows if r["role"] == role)
    symbol, engine, cores, pointers = SPECS[role]
    if (row["symbol"], row["engine"], row["clusters"], row["cores"], row["pc"]) != (
            symbol, engine, "4", str(cores), "0"):
        raise ValueError("geometry or symbol")
    if row["argument_kinds"].split() != ["PTR"]*pointers + ["U32"]*2:
        raise ValueError("ABI")
    raw = int(row["raw_bytes"])
    if (len(loader) != int(row["loader_bytes"]) or not 0 < raw <= len(loader) <= 16384
            or len(loader) % 64 or any(loader[raw:])
            or sha256(loader[:raw]).hexdigest() != row["raw_sha256"]
            or sha256(loader).hexdigest() != row["loader_sha256"]
            or not elf.startswith(b"\x7fELF") or sha256(elf).hexdigest() != row["elf_sha256"]):
        raise ValueError("image identity")
    return row


def bind(native, pd, kernel, loader, elf):
    """The caller owns the open session and binds once per symbol per PD."""
    from compiler.v04.commands import BUFFER, U32
    if type(pd) is not int or pd not in (0, 1) or len(kernel.signature.layout) != 1:
        raise ValueError("owner or signature")
    role, = kernel.signature.layout
    row = identify(role, loader, elf)
    symbol, engine, cores, pointers = SPECS[role]
    kinds = (BUFFER,)*pointers + (U32,)*2
    if ((kernel.symbol, kernel.cluster_count, kernel.core_count, tuple(kernel.kinds))
            != (symbol, 4, cores, kinds) or kernel.pointer_alignment != 256
            or kernel.capabilities != frozenset({"kl1."+engine})):
        raise ValueError("kernel ABI")
    native.bind(pd, kernel, {"sha256": row["loader_sha256"], "pc": 0}, loader, engine=engine)
    bound = native.kernels[pd, symbol]
    if ((bound.abi, bound.digest, bound.engine, bound.pc)
            != ((4, cores, kinds), row["loader_sha256"], engine, 0) or not bound.handle):
        raise RuntimeError("retire failed binding")
    return bound


def select(entry, middle):
    """Retain the original graph on layers without a Q5_K projection."""
    if any(entry[role]["format"] == "Q5_K" for role in ("input", "output")):
        return fold46b.layer(entry, middle)
    return plan.layer(entry, middle)
