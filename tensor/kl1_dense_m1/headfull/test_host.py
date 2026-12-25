#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check all full t02 gold vectors against the same-source host projection."""

from hashlib import sha256
import json
from pathlib import Path
from struct import pack
import subprocess
import sys


MODEL = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
MODEL_BYTES = 15537914144
OFFSET = 11006752
WEIGHT_BYTES = 417177600
WEIGHT_SHA = "3aca187e11ae144e062f7de1a8873b18e18b39c28a31427256e4f8aeafaccdb1"


def require(valid, message):
    if not valid:
        raise ValueError(message)


def tensor_sha(path, offset, size):
    digest = sha256()
    with path.open("rb") as handle:
        handle.seek(offset)
        while size:
            payload = handle.read(min(8 << 20, size))
            require(payload, "truncated tensor")
            digest.update(payload)
            size -= len(payload)
    return digest.hexdigest()


def main():
    exe, out, ref, models = map(Path, sys.argv[1:])
    weight = models / MODEL
    require(weight.stat().st_size == MODEL_BYTES, "wrong model extent")
    require(tensor_sha(weight, OFFSET, WEIGHT_BYTES) == WEIGHT_SHA, "wrong raw Q6_K tensor digest")
    manifest = out / "cases.tsv"
    gold = {}
    input_hashes = {}
    with manifest.open("x", encoding="utf-8") as cases:
        for index in range(4):
            name = f"t02-step{index}"
            directory = ref if index == 1 else ref / name
            receipt = json.loads((directory / "receipt.json").read_bytes())
            tensor = receipt["head_tensor"]
            require(receipt["step"] == index and receipt["model_file"] == MODEL and
                    (tensor["offset"], tensor["size"], tensor["sha256"]) == (OFFSET, WEIGHT_BYTES, WEIGHT_SHA),
                    "wrong t02 identity")
            activation = (directory / "q8.bin").read_bytes()
            expected = (directory / "full-y.bin").read_bytes()
            for file, data, size in (("q8.bin", activation, 2336), ("full-y.bin", expected, 993280)):
                require(len(data) == size and sha256(data).hexdigest() == receipt["outputs"][file]["sha256"],
                        f"fixture digest changed {name}/{file}")
            cases.write(f"{name}\t{directory / 'q8.bin'}\n")
            input_hashes[name] = {"activation_sha256": sha256(activation).hexdigest(),
                                  "receipt_sha256": sha256((directory / "receipt.json").read_bytes()).hexdigest()}
            gold[name] = expected

    result = subprocess.run([exe, weight, str(OFFSET), manifest, out], check=True, text=True, stdout=subprocess.PIPE)
    print(result.stdout, end="")
    prefix = gold["t02-step1"]
    nan = pack("<I", 0x7fc00000)
    gold.update(n128=prefix[:512], n4096=prefix[:16384], bad_w=nan + prefix[4:512], bad_x=nan * 128)
    actual_gold = {name.replace("_", "-"): value for name, value in gold.items()}
    proofs = {}
    reject_cases = 0
    for line in result.stdout.splitlines():
        status, case, *fields = line.split()
        require(status == "PASS", "malformed host status")
        if case == "reject-no-dma":
            reject_cases = int(fields[0])
            continue
        actual = (out / f"{case}.bin").read_bytes()
        expected = actual_gold[case]
        if actual != expected:
            first = next(index // 4 for index, pair in enumerate(zip(actual, expected)) if pair[0] != pair[1])
            raise ValueError(f"host projection {case} first difference at output row {first}")
        n, xr, wr, yw, lo, hi = map(int, fields)
        proofs[case] = {"workers": 64, "active_workers": xr, "f32_words": n,
                        "output_sha256": sha256(actual).hexdigest(), "gm_x_reads": xr, "gm_w_reads": wr,
                        "gm_y_writes": yw, "gm_to_lm_bytes": xr * 2304 + wr * 6720,
                        "lm_to_gm_bytes": yw * 64, "min_tiles_per_worker": lo, "max_tiles_per_worker": hi}
        proofs[case].update(input_hashes.get(case, {}))
    require(reject_cases == 16 and set(proofs) == set(actual_gold), "missing host cases")
    report = {"status": "PASS", "shape": [1, 2048, 248320], "zero_dma_rejects": reject_cases,
              "model": MODEL, "model_bytes": MODEL_BYTES, "weight_offset": OFFSET,
              "weight_bytes": WEIGHT_BYTES, "weight_sha256": WEIGHT_SHA, "cases": proofs}
    with (out / "host-proof.json").open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print("PASS all four full t02 vectors and N128/N4096/scale boundary gold")


if __name__ == "__main__":
    main()
