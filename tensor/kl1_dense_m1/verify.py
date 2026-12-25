#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify source and optional paired KL1 build outputs. No SDK or board calls."""
from pathlib import Path
import argparse
import hashlib
import json

HERE = Path(__file__).resolve().parent
# Manifest stem -> source directory, source stem, emitted file stem
ARTIFACTS = {
    "q5k": ("gdn", "q5k_gdn", "gdn_q5k"),
    "q6k": ("kernel", "dense_q6k", "dense_q6k"),
    "q8_0": ("q8", "q8_m1", "q8_m1"),
    "head_q6k": ("headfull", "head_q6k", "head_q6k"),
    "hc_down": ("hcdown", "hc_down", "hc_down"),
    "gdn_step": ("recurrent", "gdn_step", "gdn_step"),
    "q4k": ("q4proj", "q4k_gdn", "gdn_q4k"),
    "bf16": ("bf16", "bf16_m1", "bf16_m1"),
    "q5k_mac17": ("fold5", "fold_q5k", "fold_q5k"),
    "iq4xs": ("iq4proj", "iq4xs_m1", "iq4xs_m1"),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(value, reason):
    if not value:
        raise ValueError(reason)


def verify(name, build=None, common=None):
    directory, source, stem = ARTIFACTS[name]
    raw = (HERE / (name + ".json")).read_bytes()
    doc = json.loads(raw)
    check(sha((HERE / directory / (source + ".xpu")).read_bytes()) == doc["source_sha256"], name + " source")
    if "header_sha256" in doc:
        header = HERE / "gdn/q5k_dot.h" if name == "q5k" else common
        check(sha(header.read_bytes()) == doc["header_sha256"], name + " header")
    identity = '"{}","{}",\n     "{}"'.format(doc["symbol"], doc["numeric_contract"], sha(raw))
    check((HERE / "dense41.cpp").read_text().count(identity) == 1, name + " registration")
    check((doc["engine"], doc["pc"], doc["elf_symbol_pc"], doc["clusters"], doc["cores"]) ==
          ("cl", 0, 4, 4, 16), name + " launch")
    check(doc["image_bytes"] % 4 == 0 and doc["upload_bytes"] == (doc["image_bytes"]+63)//64*64,
          name + " extent")
    if build is None:
        return
    verify_pair(doc, build, stem, name)


def verify_pair(doc, build, stem, name):
    for side in ("a", "b"):
        base = build / side / stem
        elf = base.with_suffix(".elf").read_bytes()
        image = base.with_suffix(".bin").read_bytes()
        check(sha(elf) == doc["elf_sha256"] and elf.startswith(b"\x7fELF"), name + " ELF")
        check(sha(image) == doc["sha256"] and len(image) == doc["image_bytes"], name + " KERNEL")
        check(sha(image.ljust(doc["upload_bytes"], b"\0")) == doc["upload_sha256"], name + " upload")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--common", type=Path, default=HERE.parent / "kl1_rows12/common.h")
    parser.add_argument("--build", nargs=2, action="append", default=[], metavar=("MANIFEST", "OUTPUT"))
    parser.add_argument("--product", type=Path, help="separate MAC17 a/b build directory")
    args = parser.parse_args()
    builds = {k: Path(p) for k, p in args.build}
    check(len(args.build) == len(builds) and builds.keys() <= ARTIFACTS.keys(), "duplicate or unknown build")
    check({p.stem for p in HERE.glob("*.json")} == ARTIFACTS.keys(), "manifest set")
    for name in ARTIFACTS:
        verify(name, builds.get(name), args.common)
    if args.product:
        producer = json.loads((HERE / "q5k_mac17.json").read_bytes())["producer"]
        check((producer["engine"],producer["pc"],producer["clusters"],producer["cores"]) ==
              ("sdnn",0,4,1), "MAC17 launch")
        verify_pair(producer,args.product,"product","MAC17")
        print("PASS external MAC17 paired build")
    print(f"PASS {len(ARTIFACTS)} source registrations, {len(builds)} paired builds")


if __name__ == "__main__":
    main()
