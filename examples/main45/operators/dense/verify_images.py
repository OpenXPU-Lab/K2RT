"""Check generated ELF, raw, and padded identities against exact Dense receipts."""
import argparse
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PINS = {
    "w13ew": "3cd4a104d2d04d8ea494fee1e092d65b24efa14f11a05bfbe876d7735af1a66c",
    "w13q5": "c5cc91582f9431491929bb4e00f512c0b26fd779bc29ca071dea0864cd60d7ed",
    "w8stream": "6ec15179808fc45d7119f9e308cc50d38034be048286a78de3e9efeb4f20f402",
    "out46": "1e71ba20d7c426832c138cf5238e97c6bb28cfebafe24c5a47ff0828501c439e",
}
SHARED = {
    "sdnn": "kunlun-native-q4",
    "quant": "kunlun-q6-quant",
    "onchip": "kunlun-q6-onchip",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check(row, prefix, suffix):
    raw = prefix.with_suffix(".bin").read_bytes()
    elf = prefix.with_suffix(suffix).read_bytes()
    loader = raw.ljust(int(row["loader_bytes"]), b"\0")
    expected = [int(row["raw_bytes"]), row["raw_sha256"], row["elf_sha256"], row["loader_sha256"]]
    if [len(raw), sha(raw), sha(elf), sha(loader)] != expected:
        raise ValueError(f"{row['role']}: image identity drift")
    return elf, loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["build", "shared"])
    parser.add_argument("candidate", choices=PINS)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    manifest = (ROOT / args.candidate / "images.csv").read_bytes()
    if sha(manifest) != PINS[args.candidate]:
        parser.exit(1, "image manifest identity drift\n")
    rows = list(csv.DictReader(manifest.decode("ascii").splitlines()))
    try:
        if args.mode == "build":
            selected = {row["role"] for row in rows} - SHARED.keys()
            roles = (args.root / "a/roles").read_text().splitlines()
            if set(roles) != selected or len(roles) != len(selected):
                raise ValueError("compiled roles differ from the binding manifest")
            payloads = [(row["role"], check(row, args.root / "a" / row["role"], ".elf"))
                        for row in rows if row["role"] in selected]
            output = args.root / "admitted"
            output.mkdir()
            for name, (elf, loader) in payloads:
                (output / f"{name}.elf").write_bytes(elf)
                (output / f"{name}.bin").write_bytes(loader)
                print(f"{args.candidate}/{name}: {len(loader)} loader bytes verified")
        else:
            for row in rows:
                name = row["role"]
                if name in SHARED:
                    check(row, args.root / SHARED[name], ".linked.elf")
                    print(f"{args.candidate}/{name}: shared image verified")
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
