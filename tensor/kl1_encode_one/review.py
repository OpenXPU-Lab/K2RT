"""Gate the one-launch stock and integer-rounding images without device execution."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re

from tensor.kl1_encoder.review import TOOLCHAIN
from tensor.kl1_projection_simd.review import objdump_text, require
from tools.kl1.extract_image import image
from .component import CHUNKS, HOST_PATTERNS, VARIANTS


SOURCES = ("kl1_encode_one/build.sh", "kl1_encode_one/encode_one.xpu",
           "kl1_encoder/encode.xpu", "kl1_encoder/contract.h")
HOST_SOURCES = ("kl1_encode_one/check.sh", "kl1_encode_one/host.cpp", "kl1_encode_one/component.py",
                "kl1_encoder/host.h", "kl1_encoder/triple_component.py")
ARTIFACTS = ("bin", "elf", "asm", "sections", "ll")
MODEL_ACTIVATION = "59e0e5ee496fdb778bdbdfbf79dfcc7c9bf93470a7de40660588327bb3bc3ed6"


def digest(data):
    return sha256(data).hexdigest()


def inspect(root, phase, logs):
    symbol = "k2rt_matrix_encode_one_" + phase
    builds = [{ext: (root / arm / f"{phase}.{ext}").read_bytes() for ext in ARTIFACTS} for arm in "ab"]
    for arm, build, log in zip("ab", builds, logs, strict=True):
        for ext, data in build.items():
            require(f"{digest(data)}  /evidence/{arm}/{phase}.{ext}" in log, f"{phase}.{ext} log digest")
    first, second = builds
    for ext in ARTIFACTS:
        normalize = (lambda raw: objdump_text(raw, phase)) if ext in ("asm", "sections") else bytes
        require(normalize(first[ext]) == normalize(second[ext]), f"{phase}.{ext} independent rebuild")

    binary = first["bin"]
    ir, asm, sections = (first[ext].decode() for ext in ("ll", "asm", "sections"))
    signature = re.search(rf"define dso_local xpu_kernel void @{symbol}\(([^\n]+)\) local_", ir)
    require(signature and 'target triple = "xpu-baidu-none-gnu"' in ir and "p1:64:64" in ir, f"{phase} target")
    args = signature[1].split(", ")
    kinds = ("float addrspace(1)* ", "i8 addrspace(1)* ", '%"struct.(anonymous namespace)::Metadata" addrspace(1)* ', "i32 ", "i32 ")
    require(len(args) == len(kinds) and all(arg.startswith(kind) for arg, kind in zip(args, kinds, strict=True)), f"{phase} ABI")

    words = re.findall(r"(?m)^\s*([0-9a-f]+):\s*((?:[0-9a-f]{2} ){3}[0-9a-f]{2})", asm)
    require(len(binary) <= 8192 and binary == image(first["elf"]) and len(words) * 4 == len(binary) and
            all(int(pos, 16) == i * 4 and bytes.fromhex(data) == binary[i*4:i*4+4] for i, (pos, data) in enumerate(words)) and
            "00000000 _start:" in asm and f"00000004 {symbol}:" in asm and "<unknown>" not in asm and
            "RELOCATION RECORDS" not in sections, f"{phase} complete instruction coverage")
    frame = re.findall(r"\baddi sp, sp, -(\d+)", asm)
    require(len(frame) == 1 and 0 < int(frame[0]) < 16256 and not re.search(r"\b(?:jalr?|sync|barrier)\b", asm) and
            "addrspace(2)" not in ir, f"{phase} local-only leaf")
    reads = re.findall(r"call void @llvm\.xpu\.gm2lm\([^\n]+i32 8192\) #\d+\n\s*call void @llvm\.xpu\.mfence", ir)
    writes = [line for line in ir.splitlines() if 'call void asm sideeffect "s_lm2gm' in line]
    require(len(reads) == len(re.findall(r"\bl_gm2lm\b", asm)) == 2 and
            len(writes) == len(re.findall(r"\bs_lm2gm\b", asm)) == 4 and all("mfence" in line for line in writes) and
            sum("(i32 256," in line for line in writes) == 1 and
            sum("(i32 %4," in line for line in writes) == 3, f"{phase} DMA ingress/egress")
    require(len(re.findall(r"\bfdiv float\b", ir)) == len(re.findall(r"\bdiv_s\b", asm)) == 6 and
            '"unsafe-fp-math"="false"' in ir and not re.search(r"\b(?:fadd|fsub|fmul|fdiv) fast\b|@llvm\.f(?:ma|muladd)|\bdouble\b", ir),
            f"{phase} sequential FP32")
    return dict(symbol=symbol, pc=0, words=8, payload_bytes=len(binary), registration_bytes=(len(binary) + 63) & ~63,
                local_frame_bytes=int(frame[0]), gm2lm_sites=2, lm2gm_sites=4,
                fp32_division_sites=6, float_to_int_sites=len(re.findall(r"\bfptosi float\b", ir)),
                sha256={ext: digest(raw) for ext, raw in first.items()}, rebuilt_sha256={ext: digest(raw) for ext, raw in second.items()})


def review(root):
    src = Path(__file__).parent.parent
    logs = [(root / f"build-{arm}.log").read_text(encoding="utf-8-sig") for arm in "ab"]
    sources = {name: digest((src / name).read_bytes()) for name in SOURCES}
    for log in logs:
        require(log.splitlines()[0] == "/archive.tar.gz: OK", "frozen archive")
        for name, value in sources.items():
            require(f"{value}  tensor/{name}" in log, "build source " + name)
        for name, value in TOOLCHAIN.items():
            require(re.search(rf"(?m)^{value}  [^\n]+/{re.escape(name)}$", log), "toolchain " + name)
    require(logs[0].splitlines()[1] != logs[1].splitlines()[1], "cold process paths")
    kernels = {phase: inspect(root, phase, logs) for phase in VARIANTS}
    require(kernels["stock"]["float_to_int_sites"] == 3 and kernels["bits"]["float_to_int_sites"] == 0,
            "integer rounding replaced FP32-to-integer conversions")
    host = (root / "host-check.log").read_bytes()
    guard, *rows = map(json.loads, host.decode().splitlines())
    expected = {(label, k, chunk) for k in (2048, 6144) for label in HOST_PATTERNS for chunk in CHUNKS}
    real = [row for row in rows if row["label"] == "decode"]
    if real:
        expected.update(("decode", 2048, chunk) for chunk in CHUNKS)
        require(all(row["input_sha256"] == MODEL_ACTIVATION for row in real), "real fixture identity")
    require(guard == dict(event="one_host_guard_pass", geometry=4, shapes=11) and
            {(row["label"], row["k"], row["chunk"]) for row in rows} == expected and len(rows) == len(expected) and
            all(row["event"] == "one_host_pass" and tuple(row["checked_variants"]) == VARIANTS and
                row["status"] == int(row["label"] in ("invalid", "overflow")) for row in rows), "CPU replay coverage")
    return dict(schema="k2rt-kl1-encode-one-review/v1", device_execution=False, clusters=4, cores=16,
                sources_sha256=sources, host_sources_sha256={name: digest((src / name).read_bytes()) for name in HOST_SOURCES},
                host_sha256=digest(host), build_logs_sha256={arm: digest((root / f"build-{arm}.log").read_bytes()) for arm in "ab"},
                host_cases=len(rows), real_host_cases=len(real), shapes=[2048, 6144], chunks=CHUNKS, kernels=kernels)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    (args.evidence / "review.json").write_text(json.dumps(review(args.evidence), indent=2) + "\n", encoding="ascii", newline="\n")
    print("K2RT_MATRIX_ENCODE_ONE_DUAL_COLD_REVIEW_PASS")
