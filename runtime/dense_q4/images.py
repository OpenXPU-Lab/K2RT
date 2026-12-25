# SPDX-License-Identifier: Apache-2.0
"""Read-only Common image check. Stack uses 384. Explicit 374 is for comparison only."""
import argparse
import hashlib
from pathlib import Path

PINS = Path(__file__).resolve().with_name("images384.sha256")
FA = "kunlun-pp-flash-attn.bin"
DENY = "b69784a3db0c9be2001f91650749c2da482689eb6ec1c49909a2b3efb6501685"
REPAIR = "949a1daaf30158a874a9bb6a84ac6abc649b4d4ac6fa32e7f454a87561bb2ae5"
BUILD_ONLY = "e6904473a53d277df1418351da1363d99c61981d141d6ff72c8b1d90233d6eb7"
BASE = "c8545016a7972d30d3265fd49a0a15952b41a8cc4b4b1877de88dc00bf8a6f14"
LIVE = "a21c477dbea20a0eec6528655bb47720b59312b4bf3724b1f9a3c064899ea2c7"
EXTRA = frozenset(
    "kunlun-" + name + ext
    for name in ("kv-max-visible57", "kv-max-slots58", "kv-max-rows58", "flash-kq-row58", "flash-pv-row58")
    for ext in (".bin", ".entry")
)


def _digest(hashes):
    lines = sorted(f"{pin}  {name}\n" for name, pin in hashes.items())
    return hashlib.sha256("".join(lines).encode("ascii")).hexdigest()


def validate(hashes, count=384):
    """Check digest records alone. A valid manifest is not a check of installed files."""
    if type(count) is not int or count not in (374, 384) or len(hashes) != count:
        raise ValueError("explicit inventory size required")
    if hashes.get(FA) != REPAIR or DENY in hashes.values():
        raise ValueError("M64 Flash repair required")
    if EXTRA.intersection(hashes) != (EXTRA if count == 384 else set()):
        raise ValueError("wrong ROW image set")
    base = {name: pin for name, pin in hashes.items() if name not in EXTRA}
    if _digest(base) != BASE:
        raise ValueError("base image drift")
    # Reconstruct a digest only. Never accept, read or write a legacy FA as a replacement.
    if _digest({**base, FA: DENY}) != BUILD_ONLY:
        raise ValueError("the other 373 files changed")
    if count == 384 and _digest(hashes) != LIVE:
        raise ValueError("ROW image drift")
    return LIVE if count == 384 else BASE


def inventory(count=384):
    raw = PINS.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LIVE:
        raise ValueError("packaged manifest drift")
    pins = {key: pin for pin, key in (line.split() for line in raw.decode("ascii").splitlines())}
    validate(pins, 384)
    if count == 374:
        pins = {key: pin for key, pin in pins.items() if key not in EXTRA}
    validate(pins, count)
    return pins


def loader_bytes(size):
    if type(size) is not int or size <= 0 or size > 16128:
        raise ValueError("ROW loader exceeds 16 KiB or is empty")
    return ((size + 255) // 256 + 1) * 256


def check_images(root, count=384):
    """Check a closed flat directory. Does not attest loaded programs or grant device access."""
    root = Path(root)
    expected = inventory(count)
    if not root.is_dir() or root.is_symlink() or root.resolve() != root.absolute():
        raise ValueError("bad root")
    entries = list(root.iterdir())
    if {entry.name for entry in entries} != set(expected):
        raise ValueError("image inventory mismatch")
    for entry in entries:
        if entry.is_symlink() or not entry.is_file():
            raise ValueError("not a regular file: " + entry.name)
        if entry.name in EXTRA and entry.suffix == ".bin":
            loader_bytes(entry.stat().st_size)
        digest = hashlib.sha256()
        with entry.open("rb") as src:
            for chunk in iter(lambda: src.read(65536), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected[entry.name]:
            raise ValueError("image drift: " + entry.name)
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image_directory", type=Path)
    parser.add_argument("--comparison-374", action="store_true")
    opts = parser.parse_args()
    print("verified files", check_images(opts.image_directory, 374 if opts.comparison_374 else 384))
