"""Freeze standard Q4_0/Q8_0 test bytes and an independent FP32 reference."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import struct


MODEL_SHA = "c5415f8989bf88a8288f1b55a3cc371af53c07b0faa220a63bd7a990cfaba078"
MODEL_BYTES = 2679710688
BLOCK = {4: 18, 8: 34}
TILE = 1024


def digest(value):
    return hashlib.sha256(value).hexdigest()


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def unpack_blocks(data, bits):
    weights = []
    block_bytes = BLOCK[bits]
    for start in range(0, len(data), block_bytes):
        scale, = struct.unpack_from("<e", data, start)
        if not math.isfinite(scale):
            raise ValueError("nonfinite binary16 scale")
        raw = data[start + 2:start + block_bytes]
        if bits == 4:
            quants = [n % 16 - 8 for n in raw] + [n // 16 - 8 for n in raw]
        else:
            quants = struct.unpack("32b", raw)
        weights.extend(scale * quant for quant in quants)
    return weights


def synthetic_rows(bits, rows, cols, seed):
    scales = (0, 0x8000, 1, 0x83FF, 0x0400, 0x3555, 0xBC00, 0x4100, 0x7BFF)
    rng = random.Random(seed)
    block_cols = ceil_div(cols, 32)
    for row in range(rows):
        payload = bytearray()
        for block in range(block_cols):
            payload += struct.pack("<H", scales[(row + block) % len(scales)])
            if bits == 4:
                payload += bytes(rng.randrange(256) for _ in range(16))
            else:
                payload += bytes((0, 128, 127, 255))
                payload += bytes(rng.randrange(256) for _ in range(28))
        yield bytes(payload)


def read_gguf_tensors(source):
    # The enclosing caller first verifies the full, pinned source bytes.
    def get(fmt):
        return struct.unpack("<" + fmt, source.read(struct.calcsize("<" + fmt)))[0]

    def string():
        return source.read(get("Q")).decode("utf-8")

    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip(kind):
        if kind == 8:
            source.seek(get("Q"), 1)
        elif kind == 9:
            subtype, count = get("I"), get("Q")
            if subtype in sizes:
                source.seek(sizes[subtype] * count, 1)
            else:
                for _ in range(count):
                    skip(subtype)
        else:
            source.seek(sizes[kind], 1)

    if get("4s") != b"GGUF" or get("I") != 3:
        raise ValueError("expected little-endian GGUF v3")
    tensor_count, field_count = get("Q"), get("Q")
    alignment = 32
    for _ in range(field_count):
        key, kind = string(), get("I")
        if key == "general.alignment":
            if kind != 4:
                raise ValueError("invalid alignment type")
            alignment = get("I")
        else:
            skip(kind)
    tensors = {}
    for _ in range(tensor_count):
        name = string()
        shape = [get("Q") for _ in range(get("I"))]
        tensors[name] = (shape, get("I"), get("Q"))
    if alignment < 32 or alignment & (alignment - 1):
        raise ValueError("invalid GGUF data alignment")
    return ceil_div(source.tell(), alignment) * alignment, tensors


def write_case(root, index, name, bits, cols, batch, data, provenance):
    rows = len(data)
    blocks = ceil_div(cols, 32)
    tiles = ceil_div(cols, TILE)
    padded_cols = tiles * TILE
    padded_rows = ceil_div(rows, 16) * 16
    packed_stride = padded_cols // 32 * BLOCK[bits]
    raw = b"".join(data)
    packed = b"".join(row.ljust(packed_stride, b"\0") for row in data)
    if any(len(row) != blocks * BLOCK[bits] for row in data):
        raise ValueError("unexpected packed row length")
    decoded = [unpack_blocks(row, bits)[:cols] for row in data]
    # Invalid input/weight lanes are poisoned, so taking a padded K operand fails.
    predecoded = [value for row in decoded for value in row + [math.nan] * (padded_cols - cols)]
    rng = random.Random(index + 13137)
    inputs = [[f32(rng.uniform(-1, 1)) for _ in range(cols)] for _ in range(batch)]
    inputs[0][0] = -0.0
    activation = [value for token in inputs for value in token + [math.nan] * (padded_cols - cols)]
    expected = []
    for token in inputs:
        for row in decoded:
            acc = 0.0
            for weight, x in zip(row, token, strict=True):
                acc = f32(acc + f32(weight * x))
            expected.append(acc)
        expected.extend([0.0] * (padded_rows - rows))
    values = {"compact": raw, "packed": packed}
    for name_suffix, data32 in (("decoded", predecoded), ("x", activation), ("oracle", expected)):
        values[name_suffix] = struct.pack(f"<{len(data32)}f", *data32)
    files = {}
    for name_suffix, payload in values.items():
        filename = f"{index:02d}-{name_suffix}.bin"
        (root / filename).write_bytes(payload)
        files[name_suffix] = {"path": filename, "bytes": len(payload), "sha256": digest(payload)}
    return {"index": index, "name": name, "bits": bits, "rows": rows, "cols": cols,
            "batch": batch, "rows_padded": padded_rows, "cols_padded": padded_cols,
            "packed_row_stride": packed_stride, "files": files, "provenance": provenance}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.model.open("rb") as source:
        if args.model.stat().st_size != MODEL_BYTES or hashlib.file_digest(source, "sha256").hexdigest() != MODEL_SHA:
            raise ValueError("unpinned MiniCPM model")
        source.seek(0)
        data_base, tensors = read_gguf_tensors(source)
        args.output.mkdir()
        cases = []
        synthetic = [(4, 3, 1, 2), (8, 17, 33, 1), (4, 19, 1025, 3),
                     (8, 7, 2049, 5), (4, 273, 97, 2), (8, 1, 31, 8)]
        for bits, rows, cols, batch in synthetic:
            index = len(cases)
            data = list(synthetic_rows(bits, rows, cols, index + 56))
            provenance = {"kind": "synthetic", "seed": index + 56,
                          "values": "including signed zero, subnormal and finite extremal binary16 scales"}
            cases.append(write_case(args.output, index, f"synthetic-{index}", bits, cols, batch, data, provenance))
        for name, first, rows, batch in (("blk.0.attn_q.weight", 7, 33, 1),
                                         ("blk.0.ffn_down.weight", 11, 17, 2)):
            shape, kind, offset = tensors[name]
            cols, full_rows = shape
            if kind != 8 or cols % 32 or first + rows > full_rows:
                raise ValueError("unexpected pinned Q8_0 source range")
            stride = cols // 32 * BLOCK[8]
            start = data_base + offset + first * stride
            source.seek(start)
            data = [source.read(stride) for _ in range(rows)]
            provenance = {"kind": "gguf_slice", "model_sha256": MODEL_SHA,
                          "model_bytes": MODEL_BYTES, "tensor": name, "ggml_type": kind,
                          "tensor_shape_k_n": shape, "first_row": first, "offset_bytes": start,
                          "bytes": rows * stride, "activation": "deterministic synthetic FP32"}
            cases.append(write_case(args.output, len(cases), name, 8, cols, batch, data, provenance))
    (args.output / "manifest.json").write_text(json.dumps({"cases": cases}, indent=2) + "\n", encoding="utf8")
    with (args.output / "cases.tsv").open("w", encoding="ascii", newline="\n") as out:
        for case in cases:
            print(*(case[key] for key in ("index", "bits", "rows", "cols", "batch")), sep="\t", file=out)


if __name__ == "__main__":
    main()
