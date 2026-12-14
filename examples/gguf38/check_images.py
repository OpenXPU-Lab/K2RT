# SPDX-License-Identifier: Apache-2.0
"""Verify the installed upstream images against fresh linked ELF files."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from tensor.kl1_isa8.admission import admit_files


def inspect(build, installed):
    tool = Path(os.environ["XTDK_DIR"]) / "bin/llvm-objdump"
    lock = json.loads((HERE / "images.json").read_bytes())
    if {p.stem for p in installed.glob("*.bin")} != set(lock):
        raise ValueError("unexpected installed kernel set")
    result = {}
    with tempfile.TemporaryDirectory() as scratch:
        asm = Path(scratch) / "listing"
        for name, pair in sorted(lock.items()):
            elf = build / (name + ".linked.elf")
            binary = installed / (name + ".bin")
            symbol = installed / (name + ".entry")
            if [sha256(p.read_bytes()).hexdigest() for p in (binary, symbol)] != pair:
                raise ValueError(f"unqualified image or entry for {name}")
            asm.write_bytes(subprocess.check_output([tool, "-d", elf]))
            result[name] = vars(admit_files(elf, asm, image=binary))
    return result


if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1]), Path(sys.argv[2])), sort_keys=True))
