"""Verify reproducible XtDK arithmetic images and exact replay against v0.3 source."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from tensor.kl1_encoder.review import TOOLCHAIN
from tensor.kl1_projection_simd.review import objdump_text, require
from tools.kl1.extract_image import image
from .compare import SYMBOLS


OLD_IMAGE = "28df2de7bd81384cfb6d10897f969ae87cc544a09c1d8724c2c280d8d6eb5862"
OLD_SOURCE = "b48710d1a649861679178c663e1dbdaee1ce2afaf99eedcabf2366b1fdde55dc"
EXTENSIONS = ("bin", "elf", "asm", "ll", "sections")
VECTOR = {"vvmul_s": 19, "svmul_s": 4, "vvadd_s": 1, "svadd_s": 11, "vvsub_s": 1, "svsub_s": 4}


def sha(raw):
    return sha256(raw).hexdigest()


def review(root, legacy):
    source = Path(__file__).parent
    expected = {name: sha((source / name).read_bytes()) for name in ("build.sh", "silu_mul.xpu")}
    require(sha((source.parent / "kl1_ops/ops.xpu").read_bytes()) == OLD_SOURCE, "archived arithmetic source SHA")
    prior = legacy.read_bytes()
    require(sha(prior) == OLD_IMAGE and len(prior) == 1368, "archived KERNEL SHA")
    kernels = {"legacy": dict(symbol=SYMBOLS["legacy"], words=7, pc=0, payload_bytes=len(prior),
                              registration_bytes=1408, local_frame_bytes=1088, active_workers=16, sha256={"bin": OLD_IMAGE})}
    logs = [(root / f"build-{arm}.log").read_text(encoding="utf-8-sig") for arm in "ab"]
    for log in logs:
        require(log.splitlines()[0].endswith(": OK"), "archive identity")
        for name, digest in expected.items():
            require(f"{digest}  tensor/kl1_epilogue/{name}" in log, f"source {name}")
        for name, digest in TOOLCHAIN.items():
            require(re.search(rf"(?m)^{digest}  [^\n]+/{re.escape(name)}$", log), f"toolchain {name}")
    for phase in ("scalar", "vector"):
        symbol = SYMBOLS[phase]
        arms = [{ext: (root / arm / f"{phase}.{ext}").read_bytes() for ext in EXTENSIONS} for arm in "ab"]
        a, b = arms
        for ext in EXTENSIONS:
            normal = (lambda data: objdump_text(data, phase)) if ext in ("asm", "sections") else bytes
            require(normal(a[ext]) == normal(b[ext]), f"independent rebuild {phase}.{ext}")
            for index, arm in enumerate("ab"):
                require(f"{sha(arms[index][ext])}  /evidence/{arm}/{phase}.{ext}" in logs[index], f"manifest {phase}.{ext}")
        code, ir, asm, sections = a["bin"], a["ll"].decode(), a["asm"].decode(), a["sections"].decode()
        sig = re.search(rf"define dso_local xpu_kernel void @{symbol}\(([^\n]+)\) local_", ir)
        require(sig and 'target triple = "xpu-baidu-none-gnu"' in ir and "p1:64:64" in ir, f"{phase} target")
        args = sig[1].split(", ")
        require(len(args) == 4 and all(arg.startswith("float addrspace(1)* ") for arg in args[:3]) and
                args[-1].startswith("i32 "), f"{phase} three pointers and element count")
        frame = re.findall(r"\baddi sp, sp, -(\d+)", asm)
        decoded = re.findall(r"(?m)^\s*([0-9a-f]+):\s*((?:[0-9a-f]{2} ){3}[0-9a-f]{2})", asm)
        require(len(frame) == 1 and 0 < int(frame[0]) < 16256 and not re.search(r"\bjalr?\b|<unknown>", asm) and
                "RELOCATION RECORDS" not in sections and f"00000004 {symbol}:" in asm and
                0 < len(code) <= 8192 and code == image(a["elf"]) and len(decoded) * 4 == len(code) and
                all(int(pos, 16) == i * 4 and bytes.fromhex(word) == code[i*4:i*4+4] for i, (pos, word) in enumerate(decoded)),
                f"{phase} instruction coverage")
        reads = re.findall(r"call void @llvm\.xpu\.gm2lm\([^\n]*\) #\d+\n\s*call void @llvm\.xpu\.mfence", ir)
        writes = [line for line in ir.splitlines() if 'call void asm sideeffect "s_lm2gm' in line]
        require(len(reads) == 2 and len(writes) == 1 and "mfence" in writes[0] and
                len(re.findall(r"\bl_gm2lm\b", asm)) == 2 and len(re.findall(r"\bs_lm2gm\b", asm)) == 1, f"{phase} DMA")
        emitted = {name: len(re.findall(rf"\b{name}\b", asm)) for name in VECTOR}
        require(emitted == (VECTOR if phase == "vector" else dict.fromkeys(VECTOR, 0)) and
                '"unsafe-fp-math"="false"' in ir and not re.search(r"\b(?:fadd|fsub|fmul) fast\b|\bfdiv\b|@llvm\.f(?:ma|muladd)|\bdouble\b", ir),
                f"{phase} separated FP32 arithmetic")
        kernels[phase] = dict(symbol=symbol, words=7, pc=0, payload_bytes=len(code), registration_bytes=(len(code) + 63) & ~63,
                              local_frame_bytes=int(frame[0]), max_active_workers=64, vector_sites=emitted,
                              sha256={key: sha(data) for key, data in a.items()}, rebuilt_sha256={key: sha(data) for key, data in b.items()})
    fixture_raw = (root / "fixtures/fixture.json").read_bytes()
    fixtures = json.loads(fixture_raw)["fixtures"]
    for name, expected_rows in (("decode", 1), ("prefill", 28)):
        spec = fixtures[name]
        require(spec["rows"] == expected_rows and spec["columns"] == 6144 and spec["full_layer_max_abs"] <= 3e-5,
                f"frozen {name} shape and validation")
        for tensor in ("gate", "up"):
            raw = (root / "fixtures" / f"{name}-{tensor}.f32").read_bytes()
            require(len(raw) == expected_rows * 6144 * 4 and sha(raw) == spec["sha256"][tensor], f"{name}/{tensor} fixture")
    host = (root / "host-check.log").read_bytes()
    lines = host.decode().splitlines()
    expected_cases = (("decode", 6144), ("prefill", 172032)) + tuple(("generic", n) for n in
                    (16, 272, 6144, 12304, 16384, 16400, 57360, 172032))
    for index, (label, elements) in enumerate(expected_cases):
        for arm, phase in enumerate(("scalar", "vector")):
            tile = 64 if elements <= 16384 else 128
            writes = (elements + tile - 1) // tile
            require(lines[index * 2 + arm] == f"{label} {phase} elements={elements} mismatched=0 loads={2*writes} stores={writes}",
                    "exact CPU numeric and DMA replay")
    require(len(lines) == 21 and lines[-1] == "K2RT_SILU_HOST_EXACT_PASS real_cases=2 generic_cases=8 variants=2 rejected_calls=8",
            "complete CPU receipt")
    return dict(schema="k2rt-kl1-epilogue-review/v1", device_execution=False, clusters=4, cores=16,
                archived_source_sha256=OLD_SOURCE, sources_sha256=expected, host_sha256=sha(host),
                fixture_sha256=sha(fixture_raw), kernels=kernels)


if __name__ == "__main__":
    root, legacy = (Path(arg) for arg in sys.argv[1:])
    (root / "review.json").write_text(json.dumps(review(root, legacy), indent=2) + "\n", encoding="ascii", newline="\n")
    print("K2RT_SILU_DUAL_COLD_EXACT_REVIEW_PASS")
