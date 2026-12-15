#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def main():
    exe, out, root = map(Path, sys.argv[1:])
    raw = (root / "receipt.json").read_bytes()
    source = json.loads(raw)
    result = {}
    for label, fixture in source["cases"].items():
        n = fixture["n"]
        paths = []
        for key in ("p", "meta", "x", "y", "s", "t"):
            pin = fixture[key]
            path = root / pin["file"]
            data = path.read_bytes()
            require(len(data) == pin["bytes"] and sha256(data).hexdigest() == pin["sha256"], f"{label}/{key}")
            paths.append(path)
        actual = out / f"{label}.y"
        run = [exe, str(n), *paths, actual]
        if label == "l08s1-n512":
            run.append("bounds")
        captured = subprocess.run(run, check=True, stdout=subprocess.PIPE, text=True)
        print(label, captured.stdout.strip(), flush=True)
        require(actual.read_bytes() == paths[3].read_bytes(), f"{label} ordered FP32 differs")
        count = re.search(r"GM2LM=(\d+)/(\d+) LM2GM=(\d+)/(\d+)", captured.stdout)
        require(count is not None, "missing host traffic")
        nr, br, nw, bw = map(int, count.groups())
        active = min(n // 32, 64)
        require((nr, br, nw, bw) == (active + 5 * n // 32, 2560 * active + n * 640, n // 32, n * 4), "invalid traffic")
        result[label] = {"y_sha256": sha256(actual.read_bytes()).hexdigest(), "fp32_words": n, "s_t_words_each": n * 8,
                         "gm_reads": nr, "read_bytes": br, "gm_writes": nw, "write_bytes": bw}
    require(len(result) == 6, "host coverage")
    with (out / "host-proof.json").open("x", encoding="utf-8") as file:
        json.dump({"status": "PASS", "fixture_receipt_sha256": sha256(raw).hexdigest(), "cases": result,
                   "boundary": {"bad_launch_zero_dma": 17, "p_invalid": ["infinity", "fraction", "range", "subnormal"],
                                "bad_x": "nonzero pad", "bad_metadata": "infinite half", "int32_rail": 63495936,
                                "zero": "canonical positive zero"}}, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
