# SPDX-License-Identifier: Apache-2.0
"""Four-token product variant with compact weights scales and vector EW."""

from argparse import ArgumentParser
from dataclasses import replace
import json
from pathlib import Path

from tensor.kl1_isa8.admission import require
from tensor.kl1_stream16.proof import digest

from . import contract, proof
from .contract import PACK, pack_spans, packed_reference, positional, product_spans


NAME = "product_ew"
SOURCE_PIN = "587abce30c6ba871ee1c6ab195109b2969ac61b1629376c7c22e8ac75ed6b193"
IMAGE_PIN = "7426e8a6a2841bd829f5232da2bb830a6d14c3445c991823f8172073c375cd6e"
PROVED_SHAPES = (proof.SMOKE, (4, 2048, 64, 2048), (4, 2048, 192, 2176), proof.HOLDOUT)
PRODUCT = replace(contract.PRODUCT, symbol="k2rt_hpc_four_ew_product",
                  signature=replace(contract.PRODUCT.signature, operation="hpc_four_ew_product"))


def lower_multi(pd, source, codes, metadata, weights, scales, output, shape, capacities):
    encode, product = contract.lower_multi(pd, source, codes, metadata, weights, scales, output, shape, capacities)
    return encode, replace(product, kernel=PRODUCT)


def engines():
    return {PACK.symbol: "cl", PRODUCT.symbol: "sdnn"}


def catalog(pack_dir, product_dir):
    pack_image = (pack_dir / "pack.bin").read_bytes()
    product_image = (product_dir / f"{NAME}.bin").read_bytes()
    pack_pin = contract.IMAGE_PINS["pack"]
    require(digest(pack_image) == pack_pin and digest(product_image) == IMAGE_PIN, "compact EW product binding pins")
    return {
        PACK.symbol: (dict(pc=0, sha256=pack_pin, payload_bytes=len(pack_image)), pack_image),
        PRODUCT.symbol: (dict(pc=0, sha256=IMAGE_PIN, payload_bytes=len(product_image)), product_image),
    }


def load(directory):
    require(digest(Path(__file__).with_name(f"{NAME}.xpu").read_bytes()) == SOURCE_PIN,
            "four-token compact EW product source identity")
    require(not (directory / "a").samefile(directory / "b"), "compact EW product needs two independent builds")
    builds = []
    for side in ("a", "b"):
        artifacts = {ext: (directory / side / f"{NAME}.{ext}").read_bytes() for ext in ("bin", "elf", "ll", "asm")}
        banner = f"/out/{side}/{NAME}.elf:".encode()
        require(artifacts["asm"].count(banner) == 1, "compact EW product disassembler banner")
        artifacts["asm"] = artifacts["asm"].replace(banner, f"/out/a/{NAME}.elf:".encode())
        builds.append(artifacts)
    left, right = builds
    require(left == right, "compact EW product independent images disagree")
    require(digest(left["bin"]) == IMAGE_PIN, "compact EW product image identity")
    code, frame = proof.decode_program(left, "product", None)
    return left, code, frame


def admit(pack_directory, product_directory, shapes):
    require(not (pack_directory / "a").samefile(pack_directory / "b"), "compact EW product needs two pack builds")
    pack_a, pack_code, pack_frame = proof.load_image(pack_directory / "a", "pack")
    pack_b, _, _ = proof.load_image(pack_directory / "b", "pack")
    require(pack_a == pack_b, "compact EW pack image, IR or ELF disagreement")
    product, code, frame = load(product_directory)
    for groups in sorted({shape[2] for shape in shapes}):
        proof.prove_pack(pack_code, pack_frame, groups)
    cases = [dict(shape=shape, storage_high_water_bytes=proof.prove_storage(shape, compact=True),
                  instructions=proof.prove_product(code, frame, shape, compact=True)) for shape in shapes]
    invalid = proof.prove_product(code, frame, proof.SMOKE, invalid_token=3, compact=True)
    negatives = proof.verify_rejections(pack_code, pack_frame, code, frame)
    return dict(source_sha256=SOURCE_PIN, pack_sha256=digest(pack_a["bin"]),
                images={ext: digest(blob) for ext, blob in product.items()}, cases=cases,
                rejected_configurations=negatives, invalid_token_trace=invalid)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("pack_directory", type=Path)
    cli.add_argument("product_directory", type=Path)
    cli.add_argument("--shape", type=int, nargs=4, action="append", metavar=("M", "N", "GROUPS", "PITCH"))
    args = cli.parse_args()
    shapes = args.shape or PROVED_SHAPES
    print(json.dumps(admit(args.pack_directory, args.product_directory, shapes), indent=2))


if __name__ == "__main__":
    main()
