"""Independently replay the two recorded projection rows through the vLLM CUDA epilogue."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import struct

from review_upstream import bf16, f32


FROZEN = Path(__file__).resolve().parents[2] / "frameworks/vllm/models.lock.json"
PREFIX = "model.layers.0.self_attn.q_proj."
RECEIPT = re.compile(
    r"^real checkpoint row (q3|q25) K=(\d+) W_scale=\S+ synthetic_tokens=2 "
    r"exact_I32=(-?\d+),(-?\d+) BF16_bits=(\d+),(\d+) "
    r"bias_bits=(none|\d+) output_BF16_bits=(\d+),(\d+)$", re.M,
)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def expand(word):
    return struct.unpack("<f", struct.pack("<I", word << 16))[0]


def read_rows(folder, model, inner, locked, with_bias):
    ranges = json.loads((folder / "ranges.json").read_bytes())
    checkpoint_file = ranges["weight"]["file"]
    require(checkpoint_file in locked["files"], "unknown checkpoint file for " + model)
    header_path = folder / (checkpoint_file + ".header.json")
    raw_header = header_path.read_bytes()
    header = json.loads(raw_header)
    expected = {"weight": ("I8", [inner, inner], inner), "weight_scale": ("BF16", [inner, 1], 2)}
    if with_bias:
        expected["bias"] = ("BF16", [inner], 2)
    else:
        require(PREFIX + "bias" not in header, "unexpected bias for " + model)
    require(set(ranges) == set(expected), "row inventory for " + model)
    rows = {}
    for name, (dtype, shape, size) in expected.items():
        record = ranges[name]
        key = PREFIX + name
        tensor = header[key]
        supply = folder / (name + ".row")
        row = supply.read_bytes()
        file = record["file"]
        url = f"https://huggingface.co/{locked['repo']}/resolve/{locked['revision']}/{file}"
        require(header_path.name == file + ".header.json" and record["url"] == url and
                record["published_file_sha256"] == locked["files"][file] and record["key"] == key,
                "checkpoint identity for " + model + "/" + name)
        require(tensor["dtype"] == record["dtype"] == dtype and tensor["shape"] == record["shape"] == shape and
                record["offset"] == 8 + len(raw_header) + tensor["data_offsets"][0] and
                record["length"] == size == len(row) and sha256(row).hexdigest() == record["sha256"],
                "row data identity for " + model + "/" + name)
        rows[name] = row
    return rows, ranges


def review(data, log):
    locked = json.loads(FROZEN.read_bytes())["models"]
    text = log.read_text()
    observed = {row[0]: row[1:] for row in RECEIPT.findall(text)}
    require(len(RECEIPT.findall(text)) == 2 and set(observed) == {"q3", "q25"}, "runtime receipt inventory")
    require("dynamic quantization, public ABI products and dequantization PASS" in text, "runtime tests incomplete")
    report = {}
    for model, inner, with_bias in (("q3", 2048, False), ("q25", 3584, True)):
        rows, ranges = read_rows(data / model, model, inner, locked[model], with_bias)
        weight = struct.unpack(f"<{inner}b", rows["weight"])
        scale_bits, = struct.unpack("<H", rows["weight_scale"])
        bias_bits = struct.unpack("<H", rows["bias"])[0] if with_bias else None
        w_scale = expand(scale_bits)
        bias = expand(bias_bits) if with_bias else None
        tokens = []
        for t, a_scale in enumerate((0.25, 2.0)):
            q = [127] + [(k * 29 + t * 31) % 255 - 127 for k in range(1, inner)]
            acc = sum(a * b for a, b in zip(q, weight))
            weighted = f32(f32(acc) * w_scale)
            bare = f32(weighted * a_scale)
            # Multiplication by either power of two is exact in binary64.
            result = f32(weighted * a_scale + bias) if with_bias else bare
            tokens.append(dict(index=t, x_scale=a_scale, i32=acc, no_bias_f32=bare,
                               no_bias_bf16=hex(bf16(bare)), final_fp32=result,
                               final_bf16=hex(bf16(result)), final_bf16_value=expand(bf16(result))))
        record = (str(inner), *(str(token["i32"]) for token in tokens),
                  *(str(int(token["no_bias_bf16"], 16)) for token in tokens),
                  str(bias_bits) if with_bias else "none",
                  *(str(int(token["final_bf16"], 16)) for token in tokens))
        require(record == observed[model], "independent prediction differs from " + model)
        report[model] = dict(repo=locked[model]["repo"], revision=locked[model]["revision"],
                             weight_scale_bf16=hex(scale_bits), weight_scale=w_scale,
                             bias_bf16=hex(bias_bits) if with_bias else None, bias=bias,
                             range_sha256={k:v["sha256"] for k,v in ranges.items()}, tokens=tokens)
    return dict(runtime="K2RT public ABIs with host SDK test doubles", activation="two synthetic BF16 rows",
                projection="L0 q_proj output channel 0", status="pass", models=report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("row_dir", type=Path)
    cli.add_argument("runtime_log", type=Path)
    args = cli.parse_args()
    print(json.dumps(review(args.row_dir, args.runtime_log), indent=2))
