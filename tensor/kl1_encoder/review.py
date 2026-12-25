"""Check the ABI, linked instructions, cold identity and CPU replay offline."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from tensor.kl1_projection_simd.review import objdump_text, require
from tools.kl1.extract_image import image


BUILD_SOURCES = (
    "tensor/kl1_encoder/build.sh", "tensor/kl1_encoder/contract.h", "tensor/kl1_encoder/encode.xpu",
    "tensor/kl1_encoder/sum.xpu", "tools/kl1/build_kernel.sh", "tools/kl1/extract_image.py",
)
HOST_SOURCES = ("tensor/kl1_encoder/host.h", "tensor/kl1_encoder/host.cpp", "tensor/kl1_encoder/check_host.sh")
TOOLCHAIN = {
    "clang-10": "fe2fa82e0cde40432908f01dc3ed61c00bbafd719813c714572c19a0c5d83670",
    "xpu-crt.xpu": "ddb9cd0aece220ab409fa431c0db3d5c4b07e1dd4f3477b3d959939eccfa40a3",
    "xpu-kernel.t": "68d36de836c48c671e28709dcef6c282c2455af7628277cece4b89dfdfd4c58e",
    "lld": "ac4d96e5b1ebcac1a5c0f6f8ee8f0b0047d2653907aa6b776d3dc81057b15680",
    "llvm-objdump": "b0feb87a4613b689dddc6d01a71fae00256ae9edbfc248b6cdbc57892712391c",
}
METADATA = '%"struct.k2rt_matrix::ActivationMetadata"'
CONTRACTS = {
    "scan": ("k2rt_matrix_scan", ("float", "i32"), 1, (1, 1), 0),
    "encode": ("k2rt_matrix_encode", ("float", "i32", "i8", "i8", METADATA), 4, (2, 3), 4),
    "short": ("k2rt_matrix_encode_short", ("float", "i8", "i8", METADATA), 3, (1, 5), 4),
    "sum": ("k2rt_matrix_sum", ("float",) * 5, 5, (4, 1), 0),
}


def expected_host_lines():
    def activation(m, k, physical, levels, fixture, short):
        if short:
            read = ((k + 255) // 256) * k * 4
        else:
            read = 64 * 4096 + (0 if fixture in (2, 5, 6) else m * k * 4)
        return (f"activation m={m} k={k} physical={physical} levels={levels} fixture={fixture} "
                f"short={short} read={read} written={levels * physical * k + 192}")

    for levels in (1, 2):
        for fixture in range(8):
            for short in (0, 1):
                yield activation(1, 2048, 32, levels, fixture, short)
        for m, k, phys, short in ((1, 64, 1, 1), (1, 2112, 32, 0), (3, 64, 4, 0), (5, 6144, 32, 0),
                                  (28, 2048, 32, 0), (28, 8192, 32, 0), (32, 16384, 32, 0)):
            yield activation(m, k, phys, levels, 0, short)
    for terms in (1, 3, 4):
        for m, n, src, dst in ((1, 16, 16, 16), (3, 256, 256, 256), (5, 272, 288, 320),
                               (28, 2048, 2048, 2048), (28, 8192, 8192, 8256),
                               (32, 16384, 16400, 16512), (1, 130560, 131072, 131072)):
            chunks = m * ((n + 255) // 256)
            yield f"sum m={m} n={n} from={src} to={dst} terms={terms} loads={chunks * terms} stores={chunks}"
    yield "K2RT_MATRIX_HOST_PASS activation_cases=46 reconstruction_cases=21 invalid_cases=12"


def kernel_review(root, phase, log):
    symbol, types, scalars, dma, divisions = CONTRACTS[phase]
    files = ("bin", "elf", "ll", "asm", "sections")
    first, second = [{ext: (root / arm / f"{phase}.{ext}").read_bytes() for ext in files}
                     for arm in ("final-a", "final-b")]
    for index, blobs in enumerate((first, second)):
        for ext, blob in blobs.items():
            arm = ("final-a", "final-b")[index]
            require(f"{sha256(blob).hexdigest()}  /evidence/{arm}/{phase}.{ext}" in log[index],
                    f"{phase}.{ext}: {arm} manifest")
    for ext in files:
        normalize = (lambda raw: objdump_text(raw, phase)) if ext in ("asm", "sections") else bytes
        require(normalize(first[ext]) == normalize(second[ext]), f"{phase}.{ext}: cold rebuild differs")

    ir, assembly, sections = (first[ext].decode() for ext in ("ll", "asm", "sections"))
    signature = re.search(rf"define dso_local xpu_kernel void @{symbol}\((.*)\) local_", ir)
    require(signature and 'target triple = "xpu-baidu-none-gnu"' in ir and "p1:64:64" in ir, f"{phase}: target ABI")
    args = signature[1].split(", ")
    require(len(args) == len(types) + scalars and
            all(arg.startswith(dtype + " addrspace(1)* ") for arg, dtype in zip(args, types)) and
            all(arg.startswith("i32 ") for arg in args[len(types):]), f"{phase}: parameter widths")
    code = first["bin"]
    require(0 < len(code) <= 8192 and len(code) % 4 == 0 and code == image(first["elf"]), f"{phase}: KERNEL payload")
    require("RELOCATION RECORDS" not in sections and "<unknown>" not in assembly and
            f"00000004 {symbol}:" in assembly, f"{phase}: linked entry")
    instructions = re.findall(r"(?m)^\s*([0-9a-f]+):\s*((?:[0-9a-f]{2} ){3}[0-9a-f]{2})", assembly)
    require(len(instructions) * 4 == len(code) and
            all(int(pos, 16) == i * 4 and bytes.fromhex(raw) == code[i * 4:i * 4 + 4]
                for i, (pos, raw) in enumerate(instructions)), f"{phase}: incomplete instruction decode")
    frame = re.findall(r"\baddi sp, sp, -(\d+)", assembly)
    require(len(frame) == 1 and 0 < int(frame[0]) < 16256 and not re.search(r"\bjalr?\b", assembly),
            f"{phase}: leaf kernel and local frame")

    reads = re.findall(r"call void @llvm\.xpu\.gm2lm\([^\n]*\) #\d+\n\s*call void @llvm\.xpu\.mfence", ir)
    writes = [line for line in ir.splitlines() if 'call void asm sideeffect "s_lm2gm' in line]
    require((len(reads), len(writes)) == dma and all("mfence" in line for line in writes) and
            (len(re.findall(r"\bl_gm2lm\b", assembly)), len(re.findall(r"\bs_lm2gm\b", assembly))) == dma,
            f"{phase}: fenced DMA sites")
    require((len(re.findall(r"\bfdiv float\b", ir)), len(re.findall(r"\bdiv_s\b", assembly))) == (divisions,) * 2 and
            '"unsafe-fp-math"="false"' in ir and
            not re.search(r"\b(?:fadd|fsub|fmul|fdiv) fast\b|@llvm\.f(?:ma|muladd)|\bdouble\b", ir),
            f"{phase}: FP32 arithmetic")
    if phase == "sum":
        require(len(re.findall(r"call void @llvm\.xpu\.vvadd_s\(", ir)) == 3 and
                len(re.findall(r"\bvvadd_s\b", assembly)) == 3, "sum: three ordered vector add sites")
    if phase in ("encode", "short"):
        require(any("(i32 192," in line for line in writes), f"{phase}: one full metadata write")

    return dict(symbol=symbol, pc=0, words=2 * len(types) + scalars, payload_bytes=len(code),
                registration_bytes=(len(code) + 63) & ~63, local_frame_bytes=int(frame[0]),
                dma_read_sites=dma[0], dma_write_sites=dma[1], fp32_divide_sites=divisions,
                sha256={ext: sha256(first[ext]).hexdigest() for ext in files},
                rebuilt_sha256={ext: sha256(second[ext]).hexdigest() for ext in files})


def review(root):
    source_root = Path(__file__).resolve().parents[2]
    source_hashes = {src: sha256((source_root / src).read_bytes()).hexdigest() for src in BUILD_SOURCES + HOST_SOURCES}
    logs = [(root / f"build-{arm}.log").read_text(encoding="utf-8-sig") for arm in ("final-a", "final-b")]
    for log in logs:
        require(log.splitlines()[0].endswith(": OK"), "frozen archive SHA gate")
        for file in BUILD_SOURCES:
            require(f"{source_hashes[file]}  {file}" in log, f"missing source receipt for {file}")
        for file, digest in TOOLCHAIN.items():
            require(re.search(rf"(?m)^{digest}  [^\n]+/{re.escape(file)}$", log), f"toolchain identity for {file}")
    records = {phase: kernel_review(root, phase, logs) for phase in CONTRACTS}
    log = (root / "host-check.log").read_bytes()
    require(log.decode("utf-8-sig").splitlines() == list(expected_host_lines()), "unexpected CPU replay receipt")
    container = (root / "container-id.txt").read_text(encoding="utf-8-sig").strip()
    require(re.fullmatch(r"sha256:[a-f0-9]{64}", container), "container identity")
    return dict(schema="k2rt-kl1-matrix-encoder-review/v1", clusters=4, cores=16,
                execution="xtdk_cross_compile_and_cpu_replay", device_execution=False,
                container=container, sources_sha256=source_hashes, toolchain_sha256=TOOLCHAIN,
                host_log_sha256=sha256(log).hexdigest(), activation_cases=46, reconstruction_cases=21,
                invalid_cases=12, kernels=records)


if __name__ == "__main__":
    evidence = Path(sys.argv[1])
    (evidence / "review.json").write_text(json.dumps(review(evidence), indent=2) + "\n", encoding="ascii", newline="\n")
    print("K2RT_MATRIX_ENCODER_DUAL_COLD_REVIEW_PASS")
