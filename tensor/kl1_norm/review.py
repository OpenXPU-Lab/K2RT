"""Review RMSNorm linked code, source reproducibility, fixtures, and exact CPU case coverage."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from tensor.kl1_encoder.review import TOOLCHAIN
from tensor.kl1_projection_simd.review import objdump_text, require
from tools.kl1.extract_image import image
from .compare import SYMBOLS


BASE = "c4ef30559dbf3698790737e9a4ee092e5e6fed966500d623719b2a273fec37cf"
SOURCE = "b48710d1a649861679178c663e1dbdaee1ce2afaf99eedcabf2366b1fdde55dc"
CASES = (("decode", 1, 2048), ("prefill", 28, 2048), ("edge", 1, 2048), ("wide-decode", 1, 6144),
         ("wide-prefill", 7, 6144), ("tiny", 1, 16), ("tail", 2, 272), ("stream-tail", 3, 2064),
         ("many", 65, 16), ("limit", 3, 16384), ("zero", 2, 2048))


def digest(raw):
    return sha256(raw).hexdigest()


def verify(root, legacy):
    here = Path(__file__).parent
    require(digest((here.parent / "kl1_ops/ops.xpu").read_bytes()) == SOURCE, "original arithmetic source")
    require(legacy.stat().st_size == 1648 and digest(legacy.read_bytes()) == BASE, "original RMS image")
    kernels = {"legacy": dict(symbol=SYMBOLS["legacy"], pc=0, words=7, payload_bytes=1648,
                              registration_bytes=1664, local_frame_bytes=1088, sha256={"bin": BASE})}
    sources = {file: digest((here / file).read_bytes()) for file in ("rms.xpu", "build.sh")}
    logs = [(root / f"build-{arm}.log").read_text(encoding="utf-8-sig") for arm in "ab"]
    for log in logs:
        require(log.splitlines()[0].endswith(": OK"), "archive gate")
        for name, value in sources.items():
            require(f"{value}  tensor/kl1_norm/{name}" in log, "source " + name)
        for name, value in TOOLCHAIN.items():
            require(re.search(rf"(?m)^{value}  [^\n]+/{re.escape(name)}$", log), "toolchain " + name)
    for phase in ("scalar", "vector"):
        symbol = SYMBOLS[phase]
        arms = [{ext: (root / arm / f"{phase}.{ext}").read_bytes() for ext in ("bin", "elf", "asm", "ll", "sections")}
                for arm in "ab"]
        a, b = arms
        for ext in a:
            normal = (lambda data: objdump_text(data, phase)) if ext in ("asm", "sections") else bytes
            require(normal(a[ext]) == normal(b[ext]), f"independent rebuild {phase}.{ext}")
            for index, arm in enumerate("ab"):
                require(f"{digest(arms[index][ext])}  /evidence/{arm}/{phase}.{ext}" in logs[index], "artifact manifest")
        code, ir, asm, sections = a["bin"], a["ll"].decode(), a["asm"].decode(), a["sections"].decode()
        sig = re.search(rf"define dso_local xpu_kernel void @{symbol}\(([^\n]+)\) local_", ir)
        require(sig and 'target triple = "xpu-baidu-none-gnu"' in ir and "p1:64:64" in ir, f"{phase} target")
        args = sig[1].split(", ")
        require(len(args) == 5 and all(value.startswith("float addrspace(1)* ") for value in args[:3]) and
                all(value.startswith("i32 ") for value in args[3:]), f"{phase} arguments")
        frame = re.findall(r"\baddi sp, sp, -(\d+)", asm)
        words = re.findall(r"(?m)^\s*([0-9a-f]+):\s*((?:[0-9a-f]{2} ){3}[0-9a-f]{2})", asm)
        require(len(frame) == 1 and 0 < int(frame[0]) < 16256 and not re.search(r"\bjalr?\b|<unknown>", asm) and
                "RELOCATION RECORDS" not in sections and f"00000004 {symbol}:" in asm and
                len(code) <= 8192 and code == image(a["elf"]) and len(words) * 4 == len(code) and
                all(int(pos, 16) == i * 4 and bytes.fromhex(raw) == code[i*4:i*4+4] for i, (pos, raw) in enumerate(words)),
                f"{phase} complete KERNEL")
        reads = re.findall(r"call void @llvm\.xpu\.gm2lm\([^\n]*\) #\d+\n\s*call void @llvm\.xpu\.mfence", ir)
        writes = [line for line in ir.splitlines() if 'call void asm sideeffect "s_lm2gm' in line]
        require(len(reads) == len(re.findall(r"\bl_gm2lm\b", asm)) == 3 and
                len(writes) == len(re.findall(r"\bs_lm2gm\b", asm)) == 1 and "mfence" in writes[0], f"{phase} fenced DMA")
        require(len(re.findall(r"\bfdiv float\b", ir)) == len(re.findall(r"\bdiv_s\b", asm)) == 1 and
                len(re.findall(r"\bsvmul_s\b", asm)) == len(re.findall(r"\bvvmul_s\b", asm)) == int(phase == "vector") and
                '"unsafe-fp-math"="false"' in ir and not re.search(r"\b(?:fadd|fsub|fmul) fast\b|@llvm\.f(?:ma|muladd)|\bdouble\b", ir),
                f"{phase} separated FP32")
        kernels[phase] = dict(symbol=symbol, pc=0, words=8, payload_bytes=len(code), registration_bytes=(len(code) + 63) & ~63,
                              local_frame_bytes=int(frame[0]), sha256={ext: digest(data) for ext, data in a.items()},
                              rebuilt_sha256={ext: digest(data) for ext, data in b.items()})
    raw_fixture = (root / "fixtures/fixture.json").read_bytes()
    fixture = json.loads(raw_fixture)
    gamma = (root / "fixtures/gamma.f32").read_bytes()
    require(len(gamma) == 8192 and digest(gamma) == fixture["gamma_sha256"], "frozen gamma")
    for tag, rows in (("decode", 1), ("prefill", 28)):
        spec = fixture["inputs"][tag]
        data = (root / "fixtures" / (tag + ".f32")).read_bytes()
        require((spec["rows"], spec["columns"], len(data), digest(data)) == (rows, 2048, rows * 8192, spec["source_sha256"]) and
                spec["projected_key_max_abs"] < 3e-5, "frozen " + tag)
    host = (root / "host-check.log").read_bytes()
    expected = []
    for case, rows, cols in CASES:
        output_tiles = (cols + 1023) // 1024
        reads = (cols + 2047) // 2048 + (2 if cols > 2048 else 1) * output_tiles
        for phase in ("scalar", "vector"):
            expected.append(f"{case} {phase} m={rows} k={cols} mismatched=0 reads={rows * reads} writes={rows * output_tiles}")
    expected.append("K2RT_RMS_HOST_EXACT_PASS cases=11 variants=2 rejected=10")
    require(host.decode().splitlines() == expected, "complete exact CPU replay")
    return dict(schema="k2rt-kl1-rms-review/v1", clusters=4, cores=16, device_execution=False, source_sha256=sources,
                legacy_source_sha256=SOURCE, host_sha256=digest(host), fixture_sha256=digest(raw_fixture), kernels=kernels)


if __name__ == "__main__":
    root, legacy = (Path(value) for value in sys.argv[1:])
    (root / "review.json").write_text(json.dumps(verify(root, legacy), indent=2) + "\n", encoding="ascii", newline="\n")
    print("K2RT_RMS_DUAL_COLD_EXACT_REVIEW_PASS")
