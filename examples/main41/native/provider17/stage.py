#!/usr/bin/env python3
"""Stage the private Q414 provider from a pinned, untouched public K2RT tree."""

from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


def main(public, output):
    here = Path(__file__).resolve().parent
    files = json.loads((here / "files.json").read_bytes())
    output = output.absolute()
    if output.exists():
        raise ValueError("choose a new source directory")
    with TemporaryDirectory(dir=output.parent) as scratch:
        staged = Path(scratch) / "source"
        staged.mkdir()
        for name, pins in files.items():
            if pins["public_sha256"] is None:
                continue
            item = public / name
            data = item.read_bytes()
            if sha256(data).hexdigest() != pins["public_sha256"]:
                raise ValueError(f"public source SHA-256 mismatch: {name}")
            path = staged / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        patch = str(here / "provider17.patch")
        subprocess.run(["git", "apply", "--check", patch], cwd=staged, check=True)
        subprocess.run(["git", "apply", patch], cwd=staged, check=True)
        for name, pins in files.items():
            if sha256((staged / name).read_bytes()).hexdigest() != pins["side_sha256"]:
                raise ValueError(f"private source SHA-256 mismatch: {name}")
        shutil.move(staged, output)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: python3 stage.py PUBLIC_K2RT_TREE NEW_SOURCE_DIRECTORY")
    main(*(Path(value).resolve() for value in sys.argv[1:]))
