"""Review folded output reconstruction's ABI, image identity, and guarded CPU replay."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from tensor.kl1_projection_simd.review import objdump_text, require
from tools.kl1.extract_image import image
from .folded_component import SHAPES, SYMBOL
from .review import TOOLCHAIN


def hashed(raw):
    return sha256(raw).hexdigest()


def review(root):
    directory = Path(__file__).parent
    source = {file: hashed((directory / file).read_bytes()) for file in ("build_folded.sh", "folded_sum.xpu", "contract.h")}
    artifacts = []
    for arm in "ab":
        log = (root / f"build-{arm}.log").read_text(encoding="utf-8-sig")
        require(log.splitlines()[0].endswith(": OK"), "archive gate")
        for file, digest in source.items():
            require(f"{digest}  tensor/kl1_encoder/{file}" in log, f"source {file}")
        for file, digest in TOOLCHAIN.items():
            require(re.search(rf"(?m)^{digest}  [^\n]+/{re.escape(file)}$", log), f"toolchain {file}")
        snapshot = {key: (root / arm / f"folded.{key}").read_bytes() for key in ("bin", "elf", "ll", "asm", "sections")}
        for ext, raw in snapshot.items():
            require(f"{hashed(raw)}  /evidence/{arm}/folded.{ext}" in log, f"output {arm}/{ext}")
        artifacts.append(snapshot)
    a, b = artifacts
    for ext in a:
        norm = (lambda raw: objdump_text(raw, "folded")) if ext in ("asm", "sections") else bytes
        require(norm(a[ext]) == norm(b[ext]), f"cold rebuild {ext}")
    asm, ir, sections = (a[ext].decode() for ext in ("asm", "ll", "sections"))
    signature = re.search(rf"define dso_local xpu_kernel void @{SYMBOL}\(([^\n]+)\) local_", ir)
    require(signature and 'target triple = "xpu-baidu-none-gnu"' in ir and "p1:64:64" in ir, "target ABI")
    args = signature[1].split(", ")
    require(len(args) == 8 and all(arg.startswith("float addrspace(1)* ") for arg in args[:7]) and
            args[-1].startswith("i32 "), "seven pointers and one geometry word")
    frame = re.findall(r"\baddi sp, sp, -(\d+)", asm)
    code = a["bin"]
    decoded = re.findall(r"(?m)^\s*([0-9a-f]+):\s*((?:[0-9a-f]{2} ){3}[0-9a-f]{2})", asm)
    require(len(frame) == 1 and 0 < int(frame[0]) < 16256 and not re.search(r"\bjalr?\b|<unknown>", asm) and
            "RELOCATION RECORDS" not in sections and f"00000004 {SYMBOL}:" in asm and
            0 < len(code) <= 8192 and code == image(a["elf"]) and len(decoded) * 4 == len(code) and
            all(int(pos, 16) == i * 4 and bytes.fromhex(word) == code[i*4:i*4+4] for i, (pos, word) in enumerate(decoded)),
            "fully decoded KERNEL image")
    reads = re.findall(r"call void @llvm\.xpu\.gm2lm\([^\n]*\) #\d+\n\s*call void @llvm\.xpu\.mfence", ir)
    writes = [line for line in ir.splitlines() if 'call void asm sideeffect "s_lm2gm' in line]
    require(len(reads) == 6 and len(writes) == 1 and "mfence" in writes[0] and
            len(re.findall(r"\bl_gm2lm\b", asm)) == 6 and len(re.findall(r"\bs_lm2gm\b", asm)) == 1,
            "fenced DMA sites")
    require(len(re.findall(r"call void @llvm\.xpu\.vvadd_s\(", ir)) == len(re.findall(r"\bvvadd_s\b", asm)) == 6 and
            '"unsafe-fp-math"="false"' in ir and not re.search(r"\bf(?:add|sub|mul|div)\b|\bdouble\b", ir), "ordered SIMD adds")
    host = (root / "host-check.log").read_bytes()
    events = [json.loads(line) for line in host.decode().splitlines()]
    require([item["label"] for item in events] == list(SHAPES) and
            all(item["event"] == "folded_host_pass" and item["cross_nan_word"] == "7fc0cafe" and
                (item["m"], item["n"], item["fold"]) == SHAPES[item["label"]] for item in events), "host replay coverage")
    kernel = dict(symbol=SYMBOL, pc=0, words=15, payload_bytes=len(code), registration_bytes=(len(code) + 63) & ~63,
                  local_frame_bytes=int(frame[0]), sha256={ext: hashed(raw) for ext, raw in a.items()},
                  rebuilt_sha256={ext: hashed(raw) for ext, raw in b.items()})
    return dict(schema="k2rt-kl1-folded-review/v1", device_execution=False, clusters=4, cores=16, sources_sha256=source,
                host_sha256=hashed(host), host_cases=len(events), kernels={"folded": kernel})


if __name__ == "__main__":
    root = Path(sys.argv[1])
    (root / "review.json").write_text(json.dumps(review(root), indent=2) + "\n", encoding="ascii", newline="\n")
    print("K2RT_MATRIX_FOLDED_DUAL_COLD_REVIEW_PASS")
