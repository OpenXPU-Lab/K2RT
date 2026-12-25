"""Audit both cold-built transposed Q8_0 images before a KL1 device trial."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re

from tensor.kl1_projection_simd.review import objdump_text, require
from tools.kl1.extract_image import image


def review(first, second, variant="32", source=None, build_logs=()):
    source = source if source is not None else Path(__file__).with_name("projection.xpu")
    source_digest = sha256(source.read_bytes()).hexdigest()
    for log in build_logs:
        text = log.read_text(encoding="utf-8-sig")
        found = re.search(r"(?m)^([0-9a-f]{64}) +tensor/kl1_projection_perf/projection\.xpu\s*$", text)
        require(found and found[1] == source_digest, f"{log.name}: source does not match compiled snapshot")
    interleave = variant in ("s4", "interleave", "narrow_il", "bf_il", "shared17")
    split_stream = variant == "shared17"
    bfcode = variant in ("bfcode", "bf_il")
    group = 16 if variant in ("16", "narrow_il") else 32
    require(group in (16, 32), "output tile geometry")
    weight_bytes = group * 4 * (18 if variant == "s4" else 66 if bfcode else 34)
    weight_dma_bytes = weight_bytes // (2 if bfcode else 1)
    output_bytes = group * 4
    records = {}
    vector_sequence = (["vvmul_s"] * 4 + ["svmul_s"] * 4 + ["vvadd_s"] * 4 if interleave else
                       ["vvmul_s", "vvmul_s", "svmul_s", "vvadd_s", "svmul_s", "vvadd_s"])
    for phase in ("decode", "prefill"):
        blobs = {ext: (first / f"{phase}.{ext}").read_bytes() for ext in ("bin", "elf", "asm", "sections", "ll")}
        other = {ext: (second / f"{phase}.{ext}").read_bytes() for ext in blobs}
        for ext, data in blobs.items():
            normalize = (lambda raw: objdump_text(raw, phase)) if ext in ("asm", "sections") else bytes
            require(normalize(data) == normalize(other[ext]), f"{phase}.{ext}: cold rebuild")
        prefix = {"s4": "k2rt_perf_s4", "16": "k2rt_perf_q8_narrow", "interleave": "k2rt_perf_q8_interleaved",
                  "narrow_il": "k2rt_perf_q8_narrow_il",
                  "bfcode": "k2rt_perf_q8_bfcode", "bf_il": "k2rt_perf_q8_bf_il",
                  "shared17": "k2rt_shared17_exact"}.get(variant, "k2rt_perf_q8")
        entry = f"{prefix}_{phase}"
        ir, asm, sections = (blobs[key].decode() for key in ("ll", "asm", "sections"))
        signature = re.search(rf"define dso_local xpu_kernel void @{entry}\((.*)\) local_", ir)
        require(signature and 'target triple = "xpu-baidu-none-gnu"' in ir and "p1:64:64" in ir,
                f"{phase}: target ABI")
        args = signature[1].split(", ")
        weights = 2 if split_stream else 1
        require(len(args) == weights + 6 and all(arg.startswith("i8 addrspace(1)*") for arg in args[:weights]) and
                all(arg.startswith("float addrspace(1)*") for arg in args[weights:weights+2]) and
                all(arg.startswith("i32 ") for arg in args[weights+2:]), f"{phase}: argument widths")
        vector_ir = re.findall(r"call void @llvm\.xpu\.(vvmul_s|svmul_s|vvadd_s)\(", ir)
        require(vector_ir == vector_sequence and re.search(r"\bfadd float\b", ir) and re.search(r"\bfmul float\b", ir)
                and not re.search(r"\b(?:fadd|fmul) fast\b|@llvm\.f(?:ma|muladd)", ir)
                and '"unsafe-fp-math"="false"' in ir, f"{phase}: separate ordered device multiply/add")
        read_args = re.findall(
            r"call void @llvm\.xpu\.gm2lm\(([^\n]+)\) #\d+\n\s*call void @llvm\.xpu\.mfence", ir
        )
        sizes = [args.rsplit(", i32 ", 1)[1] for args in read_args]
        expected = (["4096", "256"] if split_stream else [str(weight_dma_bytes)]) + ["512" if phase == "decode" else "128"]
        if bfcode and phase == "decode":
            expected.reverse()
        require(len(sizes) == len(expected) + (phase == "decode") and sizes[-len(expected):] == expected,
                f"{phase}: fenced read sites")
        writes = [line for line in ir.splitlines() if 'call void asm sideeffect "s_lm2gm' in line]
        require(len(writes) == 1 and "mfence" in writes[0] and f"(i32 {output_bytes}," in writes[0],
                f"{phase}: fenced output store")
        code = blobs["bin"]
        require(code == image(blobs["elf"]) and "RELOCATION RECORDS" not in sections and "<unknown>" not in asm
                and f"00000004 {entry}:" in asm, f"{phase}: linked KERNEL section")
        decoded = re.findall(
            r"(?m)^\s*([0-9a-f]+):\s*((?:[0-9a-f]{2} ){3}[0-9a-f]{2})\s+(\S+)([^\n]*)", asm
        )
        require(len(decoded) * 4 == len(code) and all(int(pos, 16) == i * 4 and
                bytes.fromhex(word) == code[4*i:4*i+4] for i, (pos, word, _, _) in enumerate(decoded)),
                f"{phase}: instructions and payload differ")
        mnemonics = [mnemonic for _, _, mnemonic, _ in decoded]
        require([op for op in mnemonics if op in vector_sequence] == vector_sequence,
                f"{phase}: vector instruction order")
        unpacked = []
        unpack_ops = [
            "lw_lm_spill" if op == "lw_lm" and re.fullmatch(r"\s*r\d+, -\d+\(r30\)\s*", args) else op
            for _, _, op, args in decoded
        ]
        for end, op in enumerate(mnemonics):
            if op == "vvmul_s":
                loads = [i for i in range(max(0, end - 40), end) if unpack_ops[i] == "lw_lm"]
                loads_per_vector = 1 if variant == "s4" else 4 if bfcode else 2
                require(len(loads) >= loads_per_vector, f"{phase}: quant word loads")
                unpacked.append(Counter(unpack_ops[loads[-loads_per_vector]:end]))
        if variant == "s4":
            require(all(c["fix2float"] == c["sra"] == c["sw_lm"] == 8 and c["lw_lm"] == 1
                        and c["slli"] == 7 and c["mul_s"] == 0 for c in unpacked), f"{phase}: signed nibbles")
        elif bfcode:
            require(all(counts["fix2float"] == 0 and counts["lw_lm"] == 4 and counts["sw_lm"] == 8
                        and counts["and"] == 4 and counts["slli"] == 4 and counts["mul_s"] == 0
                        for counts in unpacked), f"{phase}: packed BF16 integer code expansion")
        else:
            require(all(counts["fix2float"] == 8 and counts["lw_lm"] == 2 and counts["sw_lm"] == 8
                        and counts["sra"] == 8 and counts["slli"] == 6 and counts["mul_s"] == 0
                        for counts in unpacked), f"{phase}: packed signed-byte unpack")
        frame = re.search(r"addi sp, sp, -(\d+)", asm)
        require(frame and 0 < int(frame[1]) < 16256, f"{phase}: LM frame")
        records[phase] = dict(symbol=entry, payload_bytes=len(code), pc=0, words=12 if split_stream else 10,
                              stack_frame_bytes=int(frame[1]), dma_read_sites=len(sizes), dma_write_sites=len(writes),
                              dma_read_sizes=sizes, vector_instruction_sites=vector_sequence,
                              paired_unpack_instruction_sites=unpacked,
                              sha256={ext: sha256(raw).hexdigest() for ext, raw in blobs.items()},
                              rebuilt_sha256={ext: sha256(raw).hexdigest() for ext, raw in other.items()})
    record = dict(schema="k2rt-kl1-q8-projection-perf-review/v1", clusters=4, cores=16, device_execution=False,
                  interleaved_accumulators=interleave,
                  layout="group32-tile128-block4-col32-row32-s4" if variant == "s4" else f"group{group}-tile128-block4-col32-row{group}-{'bfcode-' if bfcode else ''}q8_0",
                  weight_panel_bytes=weight_bytes, weight_dma_bytes=weight_dma_bytes,
                  exceptional_activations="ordered scalar FP32 continuation on KL1",
                  source_sha256=source_digest, kernels=records)
    if split_stream:
        record["layout"] = "n32-k32-separate-int8-codes-and-fp16-scales"
        record["weight_dma_spans"] = [4096, 256]
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cold_a", type=Path)
    parser.add_argument("cold_b", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("variant", nargs="?", default="32",
                        choices=("s4", "32", "16", "interleave", "narrow_il", "bfcode", "bf_il", "shared17"))
    parser.add_argument("--source", type=Path, help="compile-time projection.xpu snapshot")
    parser.add_argument("--build-logs", nargs=2, type=Path, default=(), help="bind both cold logs to the source hash")
    args = parser.parse_args()
    payload = review(args.cold_a, args.cold_b, args.variant, args.source, args.build_logs)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii", newline="\n")
    kind = "S4" if args.variant == "s4" else "Q8"
    print(f"K2RT_KL1_{kind}_PROJECTION_PERF_DUAL_BUILD_REVIEW_PASS")
