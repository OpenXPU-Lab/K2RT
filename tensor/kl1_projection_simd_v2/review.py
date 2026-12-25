"""Verify cold-built KL1 Q8 SIMD v2 entries without loading the SDK."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from compiler.v04.q8_simd_v2 import KERNELS
from tensor.kl1_projection_simd.review import objdump_text, require
from tools.kl1.extract_image import image


def review(first, second):
    records = {}
    for phase, kernel in zip(("decode", "prefill"), KERNELS, strict=True):
        blobs = {ext: (first / f"{phase}.{ext}").read_bytes() for ext in ("bin", "elf", "asm", "sections", "ll")}
        other = {ext: (second / f"{phase}.{ext}").read_bytes() for ext in blobs}
        for ext, data in blobs.items():
            normalize = (lambda raw: objdump_text(raw, phase)) if ext in ("asm", "sections") else bytes
            require(normalize(data) == normalize(other[ext]), f"{phase}.{ext}: rebuild")
        entry = kernel.symbol
        ir, asm, sections = (blobs[key].decode() for key in ("ll", "asm", "sections"))
        signature = re.search(rf"define dso_local xpu_kernel void @{entry}\((.*)\) local_", ir)
        require(signature and 'target triple = "xpu-baidu-none-gnu"' in ir and "p1:64:64" in ir, f"{phase}: target ABI")
        args = signature[1].split(", ")
        require(len(args) == 7 and args[0].startswith("i8 addrspace(1)*") and
                all(arg.startswith("float addrspace(1)*") for arg in args[1:3]) and
                all(arg.startswith("i32 ") for arg in args[3:]), f"{phase}: argument widths")
        require(re.search(r"svmul_s[^\n]*\n[^\n]*vvadd_s", asm) and re.search(r"\bfadd float\b", ir) and
                re.search(r"\bfmul float\b", ir) and not re.search(r"\b(?:fadd|fmul) fast\b|@llvm\.f(?:ma|muladd)", ir) and
                '"unsafe-fp-math"="false"' in ir, f"{phase}: SIMD and scalar FP32 arithmetic")
        reads = re.findall(r"call void @llvm\.xpu\.gm2lm\([^\n]*\) #\d+\n\s*call void @llvm\.xpu\.mfence", ir)
        writes = [ln for ln in ir.splitlines() if 'call void asm sideeffect "s_lm2gm' in ln]
        require(len(reads) == (3 if phase == "decode" else 2) and len(writes) == 1 and
                "i32 4352" in ir and "mfence" in writes[0] and "(i32 128," in writes[0], f"{phase}: DMA shape")
        code = blobs["bin"]
        require(code == image(blobs["elf"]) and "RELOCATION RECORDS" not in sections and "<unknown>" not in asm and
                f"00000004 {entry}:" in asm, f"{phase}: linked KERNEL section")
        decoded = re.findall(r"(?m)^\s*([0-9a-f]+):\s*((?:[0-9a-f]{2} ){3}[0-9a-f]{2})", asm)
        require(len(decoded) * 4 == len(code) and all(int(pos, 16) == i * 4 and
                bytes.fromhex(word) == code[4*i:4*i+4] for i, (pos, word) in enumerate(decoded)),
                f"{phase}: instructions and payload differ")
        frame = re.search(r"addi sp, sp, -(\d+)", asm)
        require(frame and 0 < int(frame[1]) < 16256, f"{phase}: LM frame")
        records[phase] = dict(symbol=entry, payload_bytes=len(code), pc=0, words=10,
                              stack_frame_bytes=int(frame[1]), dma_read_sites=len(reads), dma_write_sites=len(writes),
                              sha256={ext: sha256(raw).hexdigest() for ext, raw in blobs.items()},
                              rebuilt_sha256={ext: sha256(raw).hexdigest() for ext, raw in other.items()})
    return dict(schema="k2rt-v04-kl1-q8-simd-review/v2", clusters=4, cores=16,
                device_execution=False, kernels=records)


if __name__ == "__main__":
    payload = review(Path(sys.argv[1]), Path(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii", newline="\n")
    print("K2RT_V04_XPU1_SIMD_V2_IMAGE_REVIEW_PASS")
