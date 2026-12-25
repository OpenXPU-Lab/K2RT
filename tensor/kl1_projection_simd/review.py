"""Review independently built XPU1 SIMD projection images without loading XRE."""
import hashlib
import json
from pathlib import Path
import re
import sys

from tools.kl1.extract_image import image


PHASES = ("decode", "prefill", "prefill_packed")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def objdump_text(raw, phase):
    return re.sub(rb"(?m)^/[^:\n]+/" + phase.encode() + rb"\.elf:\s*file format ELF32-xpu$",
                  b"<build-output>: file format ELF32-xpu", raw, count=1)


def review(first, second):
    records = {}
    for phase in PHASES:
        blobs = {ext: (first / f"{phase}.{ext}").read_bytes() for ext in ("bin", "elf", "asm", "sections", "ll")}
        rebuilt = {ext: (second / f"{phase}.{ext}").read_bytes() for ext in blobs}
        for ext, raw in blobs.items():
            if ext in ("asm", "sections"):
                require(objdump_text(raw, phase) == objdump_text(rebuilt[ext], phase), f"{phase}.{ext}: rebuild")
            else:
                require(raw == rebuilt[ext], f"{phase}.{ext}: rebuild")
        entry = f"k2rt_v04_q8_simd_{phase}"
        ir, assembly, sections = (blobs[key].decode() for key in ("ll", "asm", "sections"))
        signature = re.search(rf"define dso_local xpu_kernel void @{entry}\((.*)\) local_", ir)
        require(signature and 'target triple = "xpu-baidu-none-gnu"' in ir and "p1:64:64" in ir, f"{phase}: target ABI")
        args = signature[1].split(", ")
        require(len(args) == 6 and args[0].startswith("i8 addrspace(1)*") and
                all(arg.startswith("float addrspace(1)*") for arg in args[1:3]) and
                all(arg.startswith("i32 ") for arg in args[3:]), f"{phase}: argument widths")
        require(re.search(r"svmul_s[^\n]*\n[^\n]*vvadd_s", assembly) and
                re.search(r"call void @llvm\.xpu\.svmul_s[^\n]*\n\s*call void @llvm\.xpu\.vvadd_s", ir),
                f"{phase}: multiply/add were not emitted separately")
        require(not re.search(r"\b(?:fadd|fmul) fast\b|@llvm\.f(?:ma|muladd)", ir) and
                '"unsafe-fp-math"="false"' in ir, f"{phase}: floating-point flags")
        reads = re.findall(r"call void @llvm\.xpu\.gm2lm\([^\n]*\) #\d+\n\s*call void @llvm\.xpu\.mfence", ir)
        writes = [ln for ln in ir.splitlines() if 'call void asm sideeffect "s_lm2gm' in ln]
        require(len(reads) == (3 if phase == "decode" else 2) and len(writes) == 1 and
                "i32 4352" in ir and "mfence" in writes[0] and "(i32 128," in writes[0], f"{phase}: DMA shape")
        require("RELOCATION RECORDS" not in sections and "<unknown>" not in assembly and
                f"00000004 {entry}:" in assembly, f"{phase}: image entry or link")
        code = blobs["bin"]
        require(code == image(blobs["elf"]), f"{phase}: linked KERNEL section mismatch")
        decoded = re.findall(r"(?m)^\s*([0-9a-f]+):\s*((?:[0-9a-f]{2} ){3}[0-9a-f]{2})", assembly)
        require(len(decoded) * 4 == len(code) and all(int(pos, 16) == i * 4 and
                bytes.fromhex(word) == code[4*i:4*i+4] for i, (pos, word) in enumerate(decoded)),
                f"{phase}: incomplete instruction decode")
        frame = re.search(r"addi sp, sp, -(\d+)", assembly)
        require(frame and 0 < int(frame[1]) < 16256, f"{phase}: LM frame")
        records[phase] = dict(symbol=entry, payload_bytes=len(code), pc=0, words=9,
                              stack_frame_bytes=int(frame[1]), dma_read_sites=len(reads), dma_write_sites=len(writes),
                              sha256={ext: hashlib.sha256(data).hexdigest() for ext, data in blobs.items()},
                              rebuilt_sha256={ext: hashlib.sha256(data).hexdigest() for ext, data in rebuilt.items()})
    return dict(schema="k2rt-v04-kl1-q8-simd-review/v1", clusters=4, cores=16,
                device_execution=False, kernels=records)


if __name__ == "__main__":
    payload = review(Path(sys.argv[1]), Path(sys.argv[2]))
    Path(sys.argv[3]).write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii", newline="\n")
    print("K2RT_V04_XPU1_SIMD_DUAL_BUILD_IMAGE_REVIEW_PASS")
