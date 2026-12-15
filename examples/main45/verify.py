"""Verify or stage the MAIN45 images without importing hardware libraries."""
import argparse
import hashlib
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
IMAGES = (
    ("quant.loader.bin", 3136, "594363b20fbe5917169e287248261e47401f0e5ad2ee038384a7a2fbace99f98",
     "67a0f0edc311edc0efa9b32763077866c800b27a5e856121e3f23f72639b309a"),
    ("onchip.loader.bin", 11200, "be4dbc097f3b8d0586033354fb3bff0af83aa4d0fc865fa95a27a31e2328f7cf",
     "e38ca612d5c4676c9392c9c8e9cf49c5d1ea069d22d32856774cf36438b9f859"),
    ("fold43e.bin", 4096, "5b94cd963cc2f7e5565538a26d42700975fc7573783f42ec7182cf5062913029",
     "9a089fb814845929843a03747de4bd39e9d2eee5a84477c3953656aaf38c7fc4"),
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_images(files, destination=None):
    images = []
    for path, (name, size, sha, raw_sha) in zip(files, IMAGES, strict=True):
        raw = path.read_bytes()
        image = raw.ljust(size, b"\0")
        if (len(raw) + 63) & -64 != size or digest(raw) != raw_sha or digest(image) != sha:
            raise ValueError(f"{name} differs from the measured raw or loader image")
        images.append((name, image))
    if destination is not None:
        for name, image in images:
            with (destination / name).open("xb") as stream:
                stream.write(image)
    return [name for name, _ in images]


def stage_assets(source, destination):
    plan = (ROOT / "native/plan.inc").read_text(encoding="utf-8")
    image_re = r'\{"([\w.]+)",".+?","([0-9a-f]{64})",(\d+),\d+,\d+,\{'
    constant_re = r'\{"([\w.]+)","([0-9a-f]{64})"\}'
    pins = [(name, sha, int(size)) for name, sha, size in re.findall(image_re, plan)]
    pins += [(name, sha, None) for name, sha in re.findall(constant_re, plan)]
    if len(pins) != 10 or len({name for name, _, _ in pins}) != 10:
        raise ValueError("unexpected MAIN43 full asset manifest")
    verified = []
    for name, sha, size in pins:
        data = (source / name).read_bytes()
        if (size is not None and len(data) != size) or digest(data) != sha:
            raise ValueError(f"MAIN43 full asset failed pin: {name}")
        verified.append((name, data))
    for name, data in verified:
        with (destination / name).open("xb") as stream:
            stream.write(data)
    return [name for name, _ in verified]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    images = modes.add_parser("images")
    images.add_argument("raw", type=Path, nargs=3, metavar="RAW")
    images.add_argument("--stage", type=Path)
    assets = modes.add_parser("assets")
    assets.add_argument("source", type=Path)
    assets.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        names = (verify_images(args.raw, args.stage) if args.mode == "images"
                 else stage_assets(args.source, args.destination))
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Verified {len(names)} files: {', '.join(names)}")


if __name__ == "__main__":
    sys.exit(main())
