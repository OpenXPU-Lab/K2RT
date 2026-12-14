# SPDX-License-Identifier: Apache-2.0
"""Reconstruct the real Main37 residual and prove the archived linked ROWS image."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from struct import iter_unpack, pack

from tensor.kl1_rows12 import proof
from tensor.kl1_rows12.contract import BASES, CLUSTERS, CORES, physical, reference, validate_addresses


WORDS = 3584
BYTES = WORDS * 4
SCALARS = (28, 128, 32, 1)
Q4_Y = "e33ee4e9e15669a051e3ab918f6e9f9b12f605adc37bc6efc181707f93ccbcd5"
RESIDUAL = "68beb1ee4dbecd6a346050a52c6abe68eb1451d59413534e4ea6c8a23cece43d"
MIXED_Y = "1184ccf45c79f0dffa20dac33f3f18b9f6616ae863f12f2cc2c2200d873f8223"
SOURCES = {
    "embedding": ("hidden.f32", 0, "6639bbc857f5fff50fd5270d914cae083b58820236a56a210a84b11e4367fd95"),
    "attention_o": ("projections.f32", 147456, "0e4b46513dba9cd8dda7eb210b5c93c10202b5aa99e2a56511f6d8ecaa22bf65"),
    "down": ("projections.f32", 1474560, "45b27155edb54fb6dd49c4efa2deb807afdb1b9ac8eb14e3655b113c3cb6dff2"),
    "block_out": ("hidden.f32", 114688, "252cd2a45c79ea4fe317b79132b6557a8c97cb24c7feb8552d2faf1aacdda142"),
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return sha256(raw).hexdigest()


def add(left, right):
    check(len(left) == len(right) == BYTES, "not the complete real FP32 row")
    out = bytearray()
    for (x,), (y,) in zip(iter_unpack("<f", left), iter_unpack("<f", right), strict=True):
        check(isfinite(x) and isfinite(y), "nonfinite real source")
        out.extend(pack("<f", x + y))
    return bytes(out)


def evidence(root, q4_gold, images):
    values = {}
    for name, (filename, offset, pin) in SOURCES.items():
        with (root / filename).open("rb") as stream:
            stream.seek(offset)
            values[name] = stream.read(BYTES)
        check(len(values[name]) == BYTES and digest(values[name]) == pin, f"trace row identity: {name}")
    residual = add(values["embedding"], values["attention_o"])
    check(digest(residual) == RESIDUAL and add(residual, values["down"]) == values["block_out"],
          "residual did not reconstruct the historical full block")
    source = q4_gold.read_bytes()
    check(len(source) == BYTES and digest(source) == Q4_Y, "wrong independent Q4 output")
    shape = physical(SCALARS)
    gold = reference(shape, source, residual)
    check(gold[0] == add(source, residual) and digest(gold[0]) == MIXED_Y and not any(gold[2]),
          "independent real FP32 addition or ROWS status differs")
    generic = proof.verify(images, "rows", (SCALARS,))
    raw, code, _ = proof.linked(images, "rows")
    bases = tuple(base + 256 for base in BASES)
    validate_addresses(shape, bases)
    memory = proof.Memory(shape, bases, (source, residual))
    events = 0
    for cluster in range(CLUSTERS):
        for lane in range(CORES):
            actual = proof.walk(code, proof.FRAME["rows"], shape.scalars, bases, cluster, lane, memory)
            check(actual == proof.expected(shape, bases, lane * CLUSTERS + cluster), "real DMA trace differs")
            events += len(actual)
    output = tuple(map(bytes, memory.outputs.values()))
    check(output == gold and len(memory.written) * 4 == sum(map(len, gold)), "real linked ROWS result differs")
    artifacts = dict(zip(("mixed-y.bin", "codes.bin", "status.bin"), gold, strict=True))
    artifacts.update({"residual.bin": residual, "rows.bin": raw, "rows.elf": (images / "a/rows.elf").read_bytes()})
    manifest = {"schema": "k2rt.mlp37.residual-materials.v1", "shape": list(SCALARS),
                "spans": list(shape.spans), "source_y_sha256": Q4_Y, "rf10_rows": SOURCES,
                "image": generic, "real_dma_events": events,
                "files": {name: {"bytes": len(body), "sha256": digest(body)} for name, body in artifacts.items()}}
    return artifacts, manifest


def main():
    parser = ArgumentParser(description=__doc__, allow_abbrev=False)
    for option in ("trace", "q4-gold", "image-build", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    artifacts, manifest = evidence(args.trace, args.q4_gold, args.image_build)
    artifacts["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    args.out.mkdir()
    for name, data in artifacts.items():
        with (args.out / name).open("xb") as stream:
            stream.write(data)
    print(digest(artifacts["manifest.json"]))


if __name__ == "__main__":
    main()
