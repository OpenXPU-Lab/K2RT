#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify the MAIN42 source overlay and optional base dependencies by bytes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath


HERE = Path(__file__).resolve().parent


def check(root, entries):
    for name, expected in entries.items():
        rel = PurePosixPath(name)
        if rel.is_absolute() or ".." in rel.parts or "\\" in name:
            raise ValueError(f"invalid manifest path: {name}")
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing regular source: {name}")
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"source digest mismatch: {name}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path)
    a = p.parse_args()
    data = (HERE / "manifest42.json").read_bytes()
    manifest = json.loads(data)
    if manifest["schema"] != "k2rt.main42.source-overlay.v1":
        raise ValueError("source overlay schema")
    check(HERE, manifest["files"])
    if a.repo:
        check(a.repo, manifest["base_dependencies"])
    print(json.dumps({"source_files": len(manifest["files"]), "manifest_sha256": sha256(data).hexdigest(),
                      "checked_base": a.repo is not None}, sort_keys=True))


if __name__ == "__main__":
    main()
