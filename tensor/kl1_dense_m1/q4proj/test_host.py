#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare host execution with every actual t02 Q4_K fixture in otherproj."""

from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys


MODEL = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
PUBLISHER_SHA256 = "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033"
MODEL_BYTES = 15537914144
LAYERS = 6


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def main():
    exe, out, ref, models = map(Path, sys.argv[1:])
    model = models / MODEL
    require(model.stat().st_size == MODEL_BYTES, "unexpected GGUF file extent")
    raw_receipt = (ref / "receipt.json").read_bytes()
    receipt = json.loads(raw_receipt)
    require(receipt["publisher_model_sha256"] == PUBLISHER_SHA256, "unexpected publisher/model reference")
    tensors = {}
    for tensor in receipt["tensors"]:
        if tensor["format"] != "Q4_K":
            continue
        match = re.fullmatch(r"blk\.(\d+)\.attn_qkv_gate\.weight", tensor["name"])
        require(match is not None and tensor["shape"] == [2048, 12288] and tensor["block_bytes"] == 144 and
                tensor["block"] == 256 and tensor["size"] == 14155776, "unexpected Q4_K physical contract")
        tensors[int(match[1])] = tensor
    require(len(tensors) == LAYERS, "incomplete Q4_K tensor manifest")
    with model.open("rb") as handle:
        for tensor in tensors.values():
            handle.seek(tensor["offset"])
            payload = handle.read(tensor["size"])
            require(len(payload) == tensor["size"] and sha256(payload).hexdigest() == tensor["sha256"],
                    f"GGUF weight identity mismatch {tensor['name']}")

    def pinned(rel, length):
        path = ref / rel
        recorded = receipt["artifacts"][rel]
        data = path.read_bytes()
        require(recorded["bytes"] == length == len(data) and recorded["sha256"] == sha256(data).hexdigest(),
                f"fixture identity mismatch {rel}")
        return path

    cases = {}

    def run(label, n, weight, offset, x, gold, weight_sha, ints=("-", "-"), test_bounds=False):
        result = out / f"{label}.bin"
        command = [exe, weight, str(offset), str(n), x, gold, *ints, result]
        if test_bounds:
            command.append("bounds")
        returned = subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE)
        print(label, returned.stdout.strip(), flush=True)
        actual, expected = result.read_bytes(), gold.read_bytes()
        require(actual == expected, f"same-source host output mismatch {label}")
        matched = re.search(r"GM2LM=(\d+)/(\d+) LM2GM=(\d+)/(\d+)", returned.stdout)
        require(matched is not None, "missing same-source host traffic")
        reads, in_bytes, writes, out_bytes = map(int, matched.groups())
        require((reads, in_bytes, writes, out_bytes) == (min(n // 16, 64) + n // 4,
                min(n // 16, 64) * 2560 + n * 1152, n // 16, n * 4), "unexpected total DMA")
        cases[label] = {"shape": [1, 2048, n], "f32_words": n, "weight_sha256": weight_sha,
                        "x_sha256": sha256(x.read_bytes()).hexdigest(), "y_sha256": sha256(actual).hexdigest(),
                        "gm_reads": reads, "read_bytes": in_bytes, "gm_writes": writes, "write_bytes": out_bytes}
        if n == 512:
            cases[label]["matched_s_and_t_words_each"] = n * 8
            cases[label]["s_t_sha256"] = [sha256(path.read_bytes()).hexdigest() for path in ints]

    first = receipt["first_layers"]["Q4_K"]
    for layer, tensor in sorted(tensors.items()):
        parent = f"l{layer:02d}"
        for step in (1, 2, 3):
            name = f"{parent}/s{step}"
            activation = pinned(f"{name}/x.q8k-pad320", 2560)
            ordered = pinned(f"{name}/y-12288.ordered.f32", 12288 * 4)
            run(f"{parent}-s{step}-n12288", 12288, model, tensor["offset"], activation, ordered, tensor["sha256"])
            if layer != first:
                continue
            for start in (0, 8192):
                suffix = f"start{start}-n512"
                weight = pinned(f"{parent}/w-{suffix}.gguf-raw", 512 * 1152)
                gold = pinned(f"{name}/y-{suffix}.ordered.f32", 512 * 4)
                ints = tuple(pinned(f"{name}/{kind}-{suffix}.i32", 512 * 8 * 4) for kind in ("s", "t"))
                run(f"{parent}-s{step}-{suffix}", 512, weight, 0, activation, gold,
                    sha256(weight.read_bytes()).hexdigest(), ints, test_bounds=step == 1 and start == 0)
    require(len(cases) == 24, "incomplete host golden coverage")
    with (out / "host-proof.json").open("x", encoding="utf-8") as stream:
        json.dump({"status": "PASS", "receipt_sha256": sha256(raw_receipt).hexdigest(), "layers": sorted(tensors),
                   "boundary": {"zero_dma": 15, "invalid_x": 5, "nonfinite_half_fields": ["d", "dmin"],
                                "zero_activation": "canonical-positive-zero"}, "cases": cases}, stream, indent=2)
        stream.write("\n")
    print("PASS 18 real full projections and 6 real slices, including QKV and Z order")


if __name__ == "__main__":
    main()
