"""Fail the offline image review on changed ABI, code, DMA mode, or build output."""
import argparse
import hashlib
import json
import re
from pathlib import Path

from tools.kl1.extract_image import image

ABI = {"rms": (3, 1), "add": (3, 1), "silu_mul": (3, 1), "rope_q": (3, 1),
       "rope_k_append": (4, 2), "cache_append": (3, 2), "attention_scores": (3, 2),
       "causal_softmax": (2, 2), "attention_values": (3, 2)}


def need(condition, note):
    if not condition:
        raise ValueError(note)


def review(first, second):
    records = {}
    for name, (pointers, scalars) in ABI.items():
        blobs = {ext: (first / f"{name}.{ext}").read_bytes()
                 for ext in ("asm", "sections", "ll", "elf", "bin")}
        for ext, data in blobs.items():
            need(data == (second / f"{name}.{ext}").read_bytes(), f"{name}.{ext}: rebuild")
        function = f"k2rt_v03_{name}"
        ir = blobs["ll"].decode()
        desc = re.search(rf"define dso_local xpu_kernel void @{function}\((.*?)\)", ir)
        # The function header contains addrspace(1), so lex to the end of the signature.
        need(desc and ir.count("xpu_kernel void @") == 1, f"{name}: unique kernel")
        args = re.search(rf"define dso_local xpu_kernel void @{function}\((.*)\) local_", ir)[1].split(", ")
        need(len(args) == pointers + scalars
             and all(i.startswith("float addrspace(1)*") for i in args[:pointers])
             and all(i.startswith("i32 ") for i in args[pointers:]), f"{name}: arguments")
        need('target triple = "xpu-baidu-none-gnu"' in ir and "p1:64:64" in ir,
             f"{name}: target data layout")
        need("i32 @llvm.xpu.core_id()" in ir and "i32 @llvm.xpu.load_param(i32 0)" in ir
             and "i32 @llvm.xpu.load_param(i32 2)" in ir, f"{name}: worker parameters")

        reads = re.findall(r"call void @llvm\.xpu\.gm2lm\([^\n]*, i32 0, i32 (\d+)\)", ir)
        writes = re.findall(r'call void asm sideeffect "s_lm2gm [^\n]*"\(i32 (\d+), ', ir)
        packets = [int(p) for p in reads + writes]
        need(reads and writes and all(p and p <= 1024 and p % 64 == 0 for p in packets)
             and ir.count('call void @llvm.xpu.cfghaddr(') == len(packets)
             and ir.count('call void @llvm.xpu.mfence(') == len(reads), f"{name}: DMA operations")
        need(all("mfence" in line for line in ir.splitlines() if 'call void asm sideeffect "s_lm2gm' in line),
             f"{name}: synchronous stores")
        need(ir.count("fcmp fast") == 0 and ir.count("fadd fast") == 0
             and "@llvm.fmuladd" not in ir and "@llvm.fma" not in ir, f"{name}: FP mode")

        assembly = blobs["asm"].decode()
        code = blobs["bin"]
        sections = blobs["sections"].decode()
        need(image(blobs["elf"]) == code, f"{name}: linked KERNEL section")
        need("RELOCATION RECORDS" not in sections and "<unknown>" not in assembly, f"{name}: decoded code")
        need(f"00000004 {function}:" in assembly, f"{name}: entry at CRT + 4")
        decoded = re.findall(r"(?m)^\s*([0-9a-f]+):\s*((?:[0-9a-f]{2} ){3}[0-9a-f]{2})", assembly)
        need(len(decoded) * 4 == len(code), f"{name}: decoded instruction count")
        for index, (offset, word) in enumerate(decoded):
            need(int(offset, 16) == 4 * index and code[4 * index:4 * index + 4] == bytes.fromhex(word),
                 f"{name}: assembly and code differ")
        stack = re.search(r"addi sp, sp, -(\d+)", assembly)
        need(stack and 0 < int(stack[1]) <= 16384, f"{name}: local frame")
        records[name] = {
            "entry": function, "pointers": pointers, "u32": scalars, "kernel_bytes": len(code),
            "elf_entry_offset": 0, "kernel_symbol_offset": 4, "stack_frame_bytes": int(stack[1]),
            "instructions_decoded": len(decoded), "static_dma_read_packets_b": sorted(set(map(int, reads))),
            "static_dma_write_packets_b": sorted(set(map(int, writes))),
            "sha256": {ext: hashlib.sha256(data).hexdigest() for ext, data in blobs.items()},
        }
    return {"schema": "k2rt.v03.kl1-ops.image-review/v1", "identical_rebuilt_artifacts": len(records) * 5,
            "launch_geometry": [4, 16], "active_workers": 16, "kernels": records, "device_execution": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    receipt = review(args.first, args.second)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"PASS {len(receipt['kernels'])} images, {receipt['identical_rebuilt_artifacts']} artifacts")


if __name__ == "__main__":
    main()
