"""Review separately built lean and radix short and general encoding candidates."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from tensor.kl1_projection_simd.review import objdump_text, require
from tools.kl1.extract_image import image
from .review import METADATA, TOOLCHAIN


def run(root):
    directory = Path(__file__).parent
    files = ("build_tune.sh", "short_tune.xpu", "encode_tune.xpu", "encode.xpu", "contract.h")
    source = {name: sha256((directory / name).read_bytes()).hexdigest() for name in files}
    logs = [(root / f"build-{arm}.log").read_text(encoding="utf-8-sig") for arm in "ab"]
    for log in logs:
        require(log.splitlines()[0].endswith(": OK"), "archive gate")
        for file, digest in source.items():
            require(f"{digest}  tensor/kl1_encoder/{file}" in log, f"source {file}")
        for file, digest in TOOLCHAIN.items():
            require(re.search(rf"(?m)^{digest}  [^\n]+/{re.escape(file)}$", log), f"toolchain {file}")
    result = {}
    for phase in ("short-lean", "short-radix", "encode-lean", "encode-radix"):
        short = phase.startswith("short-")
        radix = phase.endswith("-radix")
        ptrs = ("float", "i8", "i8", METADATA) if short else ("float", "i32", "i8", "i8", METADATA)
        ints = 3 if short else 5
        symbol = "k2rt_matrix_" + phase.replace("-", "_")
        variants = [{ext: (root / arm / f"{phase}.{ext}").read_bytes() for ext in ("bin", "elf", "ll", "asm", "sections")}
                    for arm in "ab"]
        first, second = variants
        for ext in first:
            normal = (lambda data: objdump_text(data, phase)) if ext in ("asm", "sections") else bytes
            require(normal(first[ext]) == normal(second[ext]), f"cold rebuild {phase}.{ext}")
            for i, arm in enumerate("ab"):
                require(f"{sha256(variants[i][ext]).hexdigest()}  /evidence/{arm}/{phase}.{ext}" in logs[i], "image SHA")
        asm, ir, sections = (first[ext].decode() for ext in ("asm", "ll", "sections"))
        signature = re.search(rf"define dso_local xpu_kernel void @{symbol}\(([^\n]+)\) local_", ir)
        require(signature and 'target triple = "xpu-baidu-none-gnu"' in ir and "p1:64:64" in ir, f"{phase} target")
        args = signature[1].split(", ")
        require(len(args) == len(ptrs) + ints and all(arg.startswith(t + " addrspace(1)* ") for arg, t in zip(args, ptrs)) and
                all(arg.startswith("i32 ") for arg in args[len(ptrs):]), f"{phase} ABI")
        frame = re.findall(r"\baddi sp, sp, -(\d+)", asm)
        code = first["bin"]
        decoded = re.findall(r"(?m)^\s*([0-9a-f]+):\s*((?:[0-9a-f]{2} ){3}[0-9a-f]{2})", asm)
        require(len(frame) == 1 and 0 < int(frame[0]) < 16256 and not re.search(r"\bjalr?\b|<unknown>", asm) and
                "RELOCATION RECORDS" not in sections and f"00000004 {symbol}:" in asm and
                0 < len(code) <= 8192 and code == image(first["elf"]) and len(decoded) * 4 == len(code) and
                all(int(pos, 16) == i * 4 and bytes.fromhex(word) == code[i*4:i*4+4] for i, (pos, word) in enumerate(decoded)),
                f"{phase} executable coverage")
        reads = re.findall(r"call void @llvm\.xpu\.gm2lm\([^\n]*\) #\d+\n\s*call void @llvm\.xpu\.mfence", ir)
        writes = [line for line in ir.splitlines() if 'call void asm sideeffect "s_lm2gm' in line]
        require(len(reads) == (1 if short else 2) and len(writes) == 5 and all("mfence" in line for line in writes) and
                any("(i32 192," in line for line in writes), f"{phase} fenced DMA")
        divisions = 5 if radix else 4
        require(len(re.findall(r"\bfdiv float\b", ir)) == len(re.findall(r"\bdiv_s\b", asm)) == divisions and
                len(re.findall(r"\bsvmul_s\b", asm)) == len(re.findall(r"\bsvadd_s\b", asm)) == int(radix) and
                '"unsafe-fp-math"="false"' in ir and not re.search(r"\b(?:fadd|fsub|fmul|fdiv) fast\b|@llvm\.f(?:ma|muladd)|\bdouble\b", ir),
                f"{phase} FP32")
        result[phase] = dict(symbol=symbol, pc=0, words=2 * len(ptrs) + ints, payload_bytes=len(code),
                             registration_bytes=(len(code) + 63) & ~63, local_frame_bytes=int(frame[0]),
                             sha256={ext: sha256(raw).hexdigest() for ext, raw in first.items()})
    host = (root / "host-check.log").read_bytes()
    lines = host.decode().splitlines()
    require(sum(line.startswith("encode m=") for line in lines) == 24 and sum(line.startswith("radix k=") for line in lines) == 36 and
            "K2RT_MATRIX_HOST_PASS activation_cases=46 reconstruction_cases=21 invalid_cases=12" in lines and
            lines[-1] == "K2RT_MATRIX_TUNE_HOST_PASS short_radix_cases=36 generic_cases=24 exact_short_replay=true", "host replay")
    return dict(schema="k2rt-kl1-matrix-tune-review/v1", clusters=4, cores=16, device_execution=False,
                sources_sha256=source, host_sha256=sha256(host).hexdigest(), kernels=result)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    (root / "review.json").write_text(json.dumps(run(root), indent=2) + "\n", encoding="ascii", newline="\n")
    print("K2RT_MATRIX_TUNE_DUAL_COLD_REVIEW_PASS")
