"""Check admitted W8 stream image files against the public ABI manifest."""
import argparse
import csv
import hashlib
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parent


def digest(data):
    return hashlib.sha256(data).hexdigest()


def header_pin(name):
    header = (ROOT / "owner.h").read_text(encoding="utf-8")
    match = re.search(rf'^#define {name} "([0-9a-f]{{64}})"$', header, re.M)
    if not match:
        raise ValueError(f"missing C ABI pin {name}")
    return match[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="admitted encode.bin/elf and ordered.bin/elf")
    args = parser.parse_args()
    csv_path = ROOT / "images.csv"
    if digest(csv_path.read_bytes()) != header_pin("K2RT44_W8STREAM_MANIFEST"):
        raise ValueError("images.csv digest differs from the header")
    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if [row["role"] for row in rows] != ["encode", "ordered"]:
        raise ValueError("expected only the two production images")
    for row in rows:
        role = row["role"]
        elf = (args.images / f"{role}.elf").read_bytes()
        loader = (args.images / f"{role}.bin").read_bytes()
        image_size = int(row["raw_bytes"])
        if not elf.startswith(b"\x7fELF") or digest(elf) != row["elf_sha256"]:
            raise ValueError(f"{role} ELF identity drift")
        if not 0 < image_size <= len(loader) or len(loader) != int(row["loader_bytes"]) or any(loader[image_size:]):
            raise ValueError(f"{role} loader extent/padding drift")
        if digest(loader) != row["loader_sha256"] or digest(loader[:image_size]) != row["raw_sha256"]:
            raise ValueError(f"{role} raw/loader identity drift")
        print(f"{role}: ELF, raw prefix, and {len(loader)} loader bytes verified")


if __name__ == "__main__":
    main()
