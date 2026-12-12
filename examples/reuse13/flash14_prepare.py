# SPDX-License-Identifier: Apache-2.0
"""Admit two upstream Flash builds and generate a deterministic graph plan."""

from argparse import ArgumentParser
from hashlib import sha1, sha256
import json
from pathlib import Path

from tensor.kl1_isa8.admission import admit_files
from .flash14 import IMAGE_SHA256, KERNELS, LICENSE_SHA256, fixture, require


UPSTREAM_COMMIT = "bd99c9dd4423d41ec2e76b1ce5d582bd19ad85bc"
COMPILE_SHA256 = "e4d1a6ed886fcd7b95b107af805d420c8302cf25d4b3f090e8e72f0bd1759b01"
ELF_SHA256 = {
    "kq-reuse1024": "dc125f3280f6924bd7df3dbcf13fb3d348e3a90f670a0b8e20bd17f5b302074d",
    "online-ordered": "37c2c5e6094e9f1119f014ba6e70bd0dc8ed8e270c0dd34588ae410bdc91c0f5",
    "pv-wide": "06d7491d6d2c65ffdffdc60c881bf2c30603c71bbb60e351d74559a8c9af248b",
    "range": "706f71d8cd08665b19465b33684a783eca70b47c882f88381f16947b04e068fd",
}
SOURCES = {
    "attention-config.h": "3674792c91c45cbd450a0e918c4b5447729770ec",
    "flash-config.h": "aa1359eafa6764091bbc8c179bcaf1ca2373695c",
    "flash-kq-device.h": "8282de0c5077e6d116935d2f184a330a3d39da16",
    "flash-online-device.h": "eac9b7e9b178d658f6abf5c822b2fc396709664c",
    "fp16-device.h": "12b6de86c9d7ea89bd467889fccb77d620f72bc5",
    "kunlun-flash-kq-reuse1024.xpu": "2072bc82797cacb77535f659f74d61203d2697bf",
    "kunlun-flash-online-ordered.xpu": "3e91c2b8c687e65c970dfc15b3d74788fe180553",
    "kunlun-flash-pv-wide.xpu": "da09dce9a672679161421ab5b27e36b23c100ed9",
    "kunlun-flash-range.xpu": "8edb22cbef785e8c8754ef5fb74d8a2b8f64b672",
}


def check_source(kernels, license_path, script):
    require(sha256(license_path.read_bytes()).hexdigest() == LICENSE_SHA256, "Flash upstream MIT notice")
    require(sha256(script.read_bytes()).hexdigest() == COMPILE_SHA256, "Flash upstream compiler script identity")
    for name, identity in SOURCES.items():
        source = (kernels / name).read_bytes()
        actual = sha1(f"blob {len(source)}\0".encode() + source).hexdigest()
        require(actual == identity, f"Flash upstream Git blob differs: {name}")


def admit_builds(build, license_path):
    notice = license_path.read_bytes()
    require(sha256(notice).hexdigest() == LICENSE_SHA256, "Flash upstream MIT notice")
    require(not (build / "a").samefile(build / "b"), "Flash requires distinct build outputs")
    payloads = {"MIT-LICENSE": notice}
    for name, (engine, symbol, _, _) in KERNELS.items():
        binaries = []
        for side in ("a", "b"):
            stem = build / side / ("kunlun-flash-" + name)
            raw, elf, listing = (stem.with_suffix(suffix) for suffix in (".bin", ".linked.elf", ".asm"))
            identity = admit_files(elf, listing, image=raw, engine=engine)
            require((identity.image_sha256, identity.elf_sha256) == (IMAGE_SHA256[name], ELF_SHA256[name]),
                    f"Flash linked image identity for {name}")
            require(stem.with_suffix(".entry").read_text("ascii").strip() == symbol, f"Flash entry symbol for {name}")
            binaries.append(raw.read_bytes())
        require(binaries[0] == binaries[1], f"Flash independent images differ for {name}")
        payloads[name + ".bin"] = binaries[0]
    return payloads


def case_plan(keys, block, prefix, order, *, add_residual=False):
    require(bool(order) and set(order) <= {"fenced", "continuous"}, "Flash14 graph order")
    inputs, _, _, _ = fixture(keys, block, prefix)
    record = dict(keys=keys, block=block, prefix=prefix, images=dict(IMAGE_SHA256), order=order,
                  inputs_sha256={name: sha256(blob).hexdigest() for name, blob in inputs.items()})
    if add_residual:
        from .flash14_residual import RESIDUAL, ROWS_IMAGE_SHA256

        record["images"]["rows"] = ROWS_IMAGE_SHA256
        record["residual_sha256"] = sha256(RESIDUAL).hexdigest()
    return record


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    source = sub.add_parser("source")
    for key in ("kernels", "license", "compile-script"):
        source.add_argument("--" + key, type=Path, required=True)
    plan = sub.add_parser("plan")
    for key in ("build", "license", "out"):
        plan.add_argument("--" + key, type=Path, required=True)
    plan.add_argument("--keys", type=int, required=True)
    plan.add_argument("--block", type=int, required=True)
    plan.add_argument("--prefix", type=int, nargs=4, required=True)
    plan.add_argument("--fenced-only", action="store_true")
    plan.add_argument("--rows-build", type=Path)
    args = parser.parse_args()
    if args.operation == "source":
        check_source(args.kernels, args.license, args.compile_script)
        print(UPSTREAM_COMMIT)
    else:
        payloads = admit_builds(args.build, args.license)
        order = ("fenced",) if args.fenced_only else ("fenced", "continuous", "continuous", "fenced")
        if args.rows_build:
            from tensor.kl1_rows12.proof import linked, verify
            from .flash14_residual import ROWS_IMAGE_SHA256, SHAPE

            proved = verify(args.rows_build, "rows", (SHAPE.scalars,))
            require(proved["image_sha256"] == ROWS_IMAGE_SHA256, "Flash14 residual linked image identity")
            payloads["rows.bin"], _, _ = linked(args.rows_build, "rows")
        record = case_plan(args.keys, args.block, args.prefix, order, add_residual=bool(args.rows_build))
        args.out.mkdir(parents=True)
        for name, payload in payloads.items():
            (args.out / name).write_bytes(payload)
        (args.out / "plan.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
