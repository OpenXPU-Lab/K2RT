"""Audit linked three-plane and six-term images, paired cold builds, and CPU replay."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from tensor.kl1_projection_simd.review import objdump_text, require
from tools.kl1.extract_image import image
from .review import TOOLCHAIN


SOURCES = ("build_triple.sh", "encode_triple.xpu", "sum_six.xpu", "encode.xpu", "contract.h")
ABI = {
    "triple": ("k2rt_matrix_encode_triple", ("float", "i32", "i8", "i8", "i8",
               '%"struct.(anonymous namespace)::TripleMetadata"'), 3, (2, 7), 6, 0),
    "six": ("k2rt_matrix_sum_six", ("float",) * 7, 1, (6, 1), 0, 5),
}


def hashed(raw):
    return sha256(raw).hexdigest()


def review(root):
    source = Path(__file__).parent
    logs = [(root / f"build-{arm}.log").read_text(encoding="utf-8-sig") for arm in "ab"]
    digests = {name: hashed((source / name).read_bytes()) for name in SOURCES}
    for log in logs:
        require(log.splitlines()[0].endswith(": OK"), "frozen archive gate")
        for name, value in digests.items():
            require(f"{value}  tensor/kl1_encoder/{name}" in log, "source " + name)
        for name, value in TOOLCHAIN.items():
            require(re.search(rf"(?m)^{value}  [^\n]+/{re.escape(name)}$", log), "toolchain " + name)
    prior = json.loads((root.parent / "review.json").read_bytes())["kernels"]["scan"]
    kernels = {"scan": prior}
    for phase, (symbol, ptrs, ints, dma, divs, adds) in ABI.items():
        blobs = [{ext: (root / arm / f"{phase}.{ext}").read_bytes() for ext in ("bin", "elf", "asm", "sections", "ll")}
                 for arm in "ab"]
        for i, arm in enumerate("ab"):
            for ext, data in blobs[i].items():
                require(f"{hashed(data)}  /evidence/{arm}/{phase}.{ext}" in logs[i], "artifact " + phase + "." + ext)
        a, b = blobs
        for ext in a:
            norm = (lambda data: objdump_text(data, phase)) if ext in ("asm", "sections") else bytes
            require(norm(a[ext]) == norm(b[ext]), "paired cold " + phase + "." + ext)
        code, ir, asm, sections = a["bin"], a["ll"].decode(), a["asm"].decode(), a["sections"].decode()
        sig = re.search(rf"define dso_local xpu_kernel void @{symbol}\(([^\n]+)\) local_", ir)
        require(sig and 'target triple = "xpu-baidu-none-gnu"' in ir and "p1:64:64" in ir, "target ABI " + phase)
        args = sig[1].split(", ")
        require(len(args) == len(ptrs) + ints and all(arg.startswith(t + " addrspace(1)* ") for arg, t in zip(args, ptrs)) and
                all(arg.startswith("i32 ") for arg in args[len(ptrs):]), "parameter sizes " + phase)
        words = re.findall(r"(?m)^\s*([0-9a-f]+):\s*((?:[0-9a-f]{2} ){3}[0-9a-f]{2})", asm)
        require(len(code) <= 8192 and code == image(a["elf"]) and len(words) * 4 == len(code) and
                all(int(pos, 16) == i * 4 and bytes.fromhex(data) == code[i*4:i*4+4] for i, (pos, data) in enumerate(words)) and
                f"00000004 {symbol}:" in asm and "<unknown>" not in asm and "RELOCATION RECORDS" not in sections,
                "executable coverage " + phase)
        frame = re.findall(r"\baddi sp, sp, -(\d+)", asm)
        require(len(frame) == 1 and 0 < int(frame[0]) < 16256 and not re.search(r"\bjalr?\b", asm), "LM leaf " + phase)
        reads = re.findall(r"call void @llvm\.xpu\.gm2lm\([^\n]*\) #\d+\n\s*call void @llvm\.xpu\.mfence", ir)
        writes = [line for line in ir.splitlines() if 'call void asm sideeffect "s_lm2gm' in line]
        require((len(reads), len(writes)) == dma and all("mfence" in line for line in writes) and
                (len(re.findall(r"\bl_gm2lm\b", asm)), len(re.findall(r"\bs_lm2gm\b", asm))) == dma, "DMA " + phase)
        require(len(re.findall(r"\bfdiv float\b", ir)) == len(re.findall(r"\bdiv_s\b", asm)) == divs and
                len(re.findall(r"call void @llvm\.xpu\.vvadd_s\(", ir)) == len(re.findall(r"\bvvadd_s\b", asm)) == adds and
                '"unsafe-fp-math"="false"' in ir and not re.search(r"\b(?:fadd|fsub|fmul|fdiv) fast\b|@llvm\.f(?:ma|muladd)|\bdouble\b", ir),
                "FP32 " + phase)
        if phase == "triple":
            require(any("(i32 256," in line for line in writes), "complete metadata publication")
        kernels[phase] = dict(symbol=symbol, pc=0, words=len(ptrs) * 2 + ints, payload_bytes=len(code),
                              registration_bytes=(len(code) + 63) & ~63, local_frame_bytes=int(frame[0]),
                              sha256={ext: hashed(data) for ext, data in a.items()},
                              rebuilt_sha256={ext: hashed(data) for ext, data in b.items()})
    host = (root / "host-check.log").read_bytes()
    events = [json.loads(line) for line in host.decode().splitlines()]
    require([event["label"] for event in events] ==
            ["decode", "prefill", "down", "wide", "max", "zero", "invalid", "sum-tail", "sum-wide", "sum-head"] and
            all(event["event"] == "triple_host_pass" for event in events), "full CPU replay")
    require([item["input_sha256"] for item in events[:2]] ==
            ["59e0e5ee496fdb778bdbdfbf79dfcc7c9bf93470a7de40660588327bb3bc3ed6",
             "1c679e4bcbe67777f5da36a644f706b991ca11586a852f00885183d6370dc7ed"], "real activation identity")
    return dict(schema="k2rt-kl1-triple-review/v1", device_execution=False, clusters=4, cores=16,
                sources_sha256=digests, host_sha256=hashed(host), host_cases=len(events), kernels=kernels)


if __name__ == "__main__":
    evidence = Path(sys.argv[1])
    (evidence / "review.json").write_text(json.dumps(review(evidence), indent=2) + "\n", encoding="ascii", newline="\n")
    print("K2RT_MATRIX_TRIPLE_DUAL_COLD_REVIEW_PASS")
