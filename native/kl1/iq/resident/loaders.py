#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Stage four MOE46 loaders or verify and bundle the original Native17 runtime images."""

import hashlib
import json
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
    _write(destination, verified)
    for name, loader in verified.items():
        print(f"{digest(loader)}  {name}")


MANIFEST = Path(__file__).with_name("assets.sha256")
MANIFEST_SHA = "d626a2428fcb376a0fe8a0f1f023c6ee30566d14fe65f03213af442aba46a387"
TOTAL_BYTES = 272128
EXTRA = frozenset(("quant.loader.bin", "onchip.loader.bin", "fold43e.bin"))


def _read_bundle(base, extra, rows):
    raw = MANIFEST.read_bytes()
    if digest(raw) != MANIFEST_SHA:
        raise ValueError("unexpected Native17 asset manifest")
    verified = {}
    total = 0
    for line in raw.decode("ascii").splitlines():
        expected, name = line.split()
        directory = rows if name[:-4] in IMAGES else extra if name in EXTRA else base
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing or changed Native17 asset {name}")
        with path.open("rb") as stream:
            data = stream.read(TOTAL_BYTES - total + 1)
        total += len(data)
        if total > TOTAL_BYTES or digest(data) != expected:
            raise ValueError(f"missing or changed Native17 asset {name}")
        verified[name] = data
    if total != TOTAL_BYTES or len(verified) != 17:
        raise ValueError("unexpected Native17 asset set")
    return verified


def verify(directory):
    """Check the owner's exact role set. Never read a model or controller config."""
    assets = _read_bundle(directory, directory, directory)
    return {"path": str(MANIFEST), "sha256": MANIFEST_SHA,
            "files": len(assets), "bytes": sum(map(len, assets.values()))}


def _write(directory, verified):
    directory.mkdir(mode=0o700)
    for name, data in verified.items():
        with (directory / name).open("xb") as stream:
            stream.write(data)


def bundle(base, extra, rows, destination):
    """Stage only the verified padded runtime inputs into a fresh private folder."""
    _write(destination, _read_bundle(base, extra, rows))
    return verify(destination)


def main(argv):
    if len(argv) == 2 and argv[0] == "--check":
        report = verify(Path(argv[1]))
    elif len(argv) == 5 and argv[0] == "--bundle":
        report = bundle(*map(Path, argv[1:]))
    elif len(argv) == 2 and not argv[0].startswith("--"):
        stage(*map(Path, argv))
        return
    else:
        raise SystemExit("usage: loaders.py INPUT_DIR NEW_OUTPUT_DIR | --check DIR | "
                         "--bundle BASE_DIR EXTRA_DIR M4_DIR NEW_DIR")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (ValueError, OSError) as error:
        raise SystemExit(str(error))
