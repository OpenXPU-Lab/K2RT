"""Independently review cold replay, launch ABI and the original instruction set."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from tensor.kl1_projection_simd.review import objdump_text, require
from tools.kl1.extract_image import image


EXTENSIONS = ("bin", "elf", "asm", "sections", "ll")
KINDS = ("workers16", "workers32", "reuse", "decoded", "dup")
PHASES = ("decode", "prefill")
FROZEN_REVIEW = "65fbb76a35cd4b30fec515cdff2bb030f5289d68bddf5fefe3f19fb34d2e6b0e"
INSTRUCTION = re.compile(r"(?m)^\s*([0-9a-f]+):\s+((?:[0-9a-f]{2} ){3}[0-9a-f]{2})\s+([^\n]+)")
SCHEMA = "k2rt-v04-projection-controls-review/v1"


def digest(raw):
    return sha256(raw).hexdigest()


def review(first, second, frozen):
    pins = (frozen / "review.json").read_bytes()
    require(digest(pins) == FROZEN_REVIEW, "frozen SIMD v2 review identity")
    baseline = json.loads(pins)["kernels"]
    records = {}
    for phase in PHASES:
        ref = {ext: (frozen / "final-a" / f"{phase}.{ext}").read_bytes() for ext in EXTENSIONS}
        require(all(digest(buf) == baseline[phase]["sha256"][ext] for ext, buf in ref.items()), f"{phase}: frozen kernel identity")
        allowed = {text.split()[0] for _, _, text in INSTRUCTION.findall(ref["asm"].decode("ascii"))}
        for kind in KINDS:
            name = f"{phase}_{kind}"
            blobs = {ext: (first / f"{name}.{ext}").read_bytes() for ext in EXTENSIONS}
            rebuilt = {ext: (second / f"{name}.{ext}").read_bytes() for ext in EXTENSIONS}
            for ext, raw in blobs.items():
                normalize = (lambda b: objdump_text(b, name)) if ext in ("asm", "sections") else bytes
                require(normalize(raw) == normalize(rebuilt[ext]), f"{name}.{ext}: independent cold rebuild")
            symbol = f"k2rt_ctl_{name}"
            ir, asm, sections = (blobs[ext].decode("ascii") for ext in ("ll", "asm", "sections"))
            signature = re.search(rf"define dso_local xpu_kernel void @{symbol}\((.*)\) local_", ir)
            require(signature and 'target triple = "xpu-baidu-none-gnu"' in ir and "p1:64:64" in ir, f"{name}: target ABI")
            args = signature[1].split(", ")
            require(len(args) == 7 and args[0].startswith("i8 addrspace(1)*") and
                    all(arg.startswith("float addrspace(1)*") for arg in args[1:3]) and
                    all(arg.startswith("i32 ") for arg in args[3:]), f"{name}: argument order and widths")
            code = blobs["bin"]
            require(code == image(blobs["elf"]) and "RELOCATION RECORDS" not in sections and "<unknown>" not in asm and
                    f"00000004 {symbol}:" in asm, f"{name}: linked KERNEL section")
            instructions = INSTRUCTION.findall(asm)
            require(len(instructions) * 4 == len(code) and all(
                int(pos, 16) == i * 4 and bytes.fromhex(word) == code[4*i:4*i+4] and text.split()[0] in allowed
                for i, (pos, word, text) in enumerate(instructions)), f"{name}: byte coverage or original instruction set")
            simd = [(i, word, text.split()[0]) for i, (_, word, text) in enumerate(instructions)
                    if text.startswith(("svmul_s ", "vvadd_s "))]
            pairs = 2 if kind == "dup" else 1
            require(len(simd) == pairs * 2 and [op for _, _, op in simd] == ["svmul_s", "vvadd_s"] * pairs and
                    all(i == simd[0][0] + off for off, (i, _, _) in enumerate(simd)) and
                    (pairs == 1 or [word for _, word, _ in simd[:2]] == [word for _, word, _ in simd[2:]]),
                    f"{name}: adjacent SIMD recurrence and duplicate operands")
            require(re.search(r"\bfadd float\b", ir) and re.search(r"\bfmul float\b", ir) and
                    not re.search(r"\b(?:fadd|fmul) fast\b|@llvm\.f(?:ma|muladd)", ir) and
                    '"unsafe-fp-math"="false"' in ir, f"{name}: scalar order and flags")
            require(bool(re.search(r"\bsitofp i32\b", ir)) == (kind != "decoded"), f"{name}: integer weight expansion")
            reads = re.findall(r"call void @llvm\.xpu\.gm2lm\([^\n]*, i32 ([^)]*)\) #\d+\n\s*call void @llvm\.xpu\.mfence", ir)
            weight = "4096" if kind == "decoded" else "4352"
            writes = [ln for ln in ir.splitlines() if 'call void asm sideeffect "s_lm2gm' in ln]
            require(len(reads) == (3 if phase == "decode" else 2) and reads.count(weight) == 1 and
                    len(writes) == 1 and "mfence" in writes[0] and "(i32 128," in writes[0], f"{name}: DMA and fence shape")
            frame = re.search(r"addi sp, sp, -(\d+)", asm)
            require(frame and 0 < int(frame[1]) < 16256, f"{name}: LM frame")
            records[name] = dict(symbol=symbol, payload_bytes=len(code), pc=0, words=10,
                                 stack_frame_bytes=int(frame[1]), dma_read_sites=len(reads), dma_write_sites=len(writes),
                                 weight_read_site_bytes=int(weight), simd_pairs_per_update=pairs,
                                 extra_instruction_mnemonics=[], sha256={ext: digest(raw) for ext, raw in blobs.items()},
                                 rebuilt_sha256={ext: digest(raw) for ext, raw in rebuilt.items()})
    require((first / "projection.xpu").read_bytes() == (second / "projection.xpu").read_bytes(), "source replay")
    return dict(schema=SCHEMA, clusters=4, cores=16, device_execution=False,
                frozen_review_sha256=FROZEN_REVIEW, frozen=baseline, kernels=records,
                generated_source_sha256=digest((first / "projection.xpu").read_bytes()))


if __name__ == "__main__":
    first, second, frozen, target = map(Path, sys.argv[1:])
    result = review(first, second, frozen)
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="ascii", newline="\n")
    print("K2RT KL1 PROJECTION CONTROLS STATIC REVIEW PASS")
