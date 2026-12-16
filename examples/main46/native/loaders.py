#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify the MOE46 images and stage their 64-byte aligned loaders."""

import hashlib
from pathlib import Path
import sys

IMAGES = {
    # role: (raw size, loader size, raw SHA256, loader SHA256)
    "gather": (8916, 8960,
               "b3ec0cbc0fb20184243991e26951bec4389049f4aec2a43f8997d6c70d1ad77d",
               "623ec4278e0a8457b8326aebc3e3be4095d5f82b525db296d042f5cbd8d98b32"),
    "mac43": (2976, 3072,
              "f9496a3a466d1dbafbbb19723e331d875aecb58c6a9f5beaf2c7c07746ebb352",
              "d7817674944cdeeda7af335a223e8340ba7fbb626250814364725c79f9b3bc5f"),
    "foldm4": (5624, 5632,
               "1923a0576392d4ec441837348e6d2730f68d3000f6d56c5321bb4af14d8b565e",
               "4d9e1ffc6e526ea25740036a9c31f2cca9e58742a722274c0120aab0bcd42704"),
    "scatter": (4600, 4608,
                "fb93c9c7e1381883d44718037cd56492861019ab905ade1a65afb23055d96cb9",
                "881aa2bab11dd5a2689808542534e4db2b59f647f4dfa7deadba814f0f29d258"),
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def stage(source, destination):
    verified = {}
    for role, (raw_size, loader_size, raw_sha, loader_sha) in IMAGES.items():
        name = f"{role}.bin"
        data = (source / name).read_bytes()
        if len(data) not in (raw_size, loader_size) or digest(data[:raw_size]) != raw_sha:
            raise ValueError(f"{name}: raw image differs from MOE46")
        loader = data.ljust(loader_size, b"\0")
        if digest(loader) != loader_sha:
            raise ValueError(f"{name}: loader differs from MOE46")
        verified[name] = loader
    destination.mkdir()
    for name, loader in verified.items():
        with (destination / name).open("xb") as stream:
            stream.write(loader)
        print(f"{digest(loader)}  {name}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: loaders.py INPUT_DIR NEW_OUTPUT_DIR")
    try:
        stage(*map(Path, sys.argv[1:]))
    except (ValueError, OSError) as error:
        raise SystemExit(str(error))
