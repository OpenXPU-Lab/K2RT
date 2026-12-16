# SPDX-License-Identifier: Apache-2.0
"""Verify the controlled FULL rebuild against its exported baseline receipt."""
from hashlib import sha256
from pathlib import Path
import sys


def receipt(path):
    return {name: digest for digest, name in map(str.split, (path / "elf.sha256").read_text().splitlines())}


def verify(baseline, candidate):
    expected = {
        "libllama.so.1": "01e9015d74712e2d0f5377c23725187ac4fcd15274883de6345f11742fc506ff",
        "libggml-cpu.so.1": "9cb31d07d42f07dc6028134aff39b5cc75bcad8b3fc54fcbfe9c6c518cb45126",
    }
    if receipt(baseline) != expected:
        raise ValueError("unexpected FULL baseline")
    observed = receipt(candidate)
    if set(observed) != set(expected) or observed["libggml-cpu.so.1"] != expected["libggml-cpu.so.1"]:
        raise ValueError("ggml CPU identity")
    for root, files in [(baseline, expected), (candidate, observed)]:
        for name, digest in files.items():
            if sha256((root / "bin" / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"ELF identity: {name}")
    if (candidate / "source-verified.json").read_bytes() != (baseline / "source-verified.json").read_bytes():
        raise ValueError("source verification baseline")
    changes = {
        path for path, before, after in map(str.split, (candidate / "source-delta.txt").read_text().splitlines())
        if before != after
    }
    if changes != {"moe-rows41.h", "regroup53.h", "routes54.h"}:
        raise ValueError("FULL source delta")
    strings = (candidate / "strings.txt").read_bytes().splitlines()
    for symbol in (b"k2rt46_top8_rows_v1", b"k2rt46_gdn_v1",
                   b"k2rt46_hc_shared_host_v1", b"k2rt46_qsa_direct_v1"):
        if symbol not in strings:
            raise ValueError(f"missing FULL ABI {symbol.decode()}")
    if b"K53 layer=%u rows=%zu verified=1 ids_order=%s" not in strings:
        raise ValueError("missing K53 audit log")
    ldd = (candidate / "ldd.txt").read_bytes()
    if b"undefined symbol" in ldd or b"not found" in ldd:
        raise ValueError("candidate linkage")
    print("PASS: source baseline, three-file MoE delta, four ABI pins, K53 format and unchanged ggml CPU")
    print("libllama.so.1", observed["libllama.so.1"])


if __name__ == "__main__":
    verify(*(Path(arg) for arg in sys.argv[1:]))
