"""Verify both independent KL1 builds and the exact host sum fixture."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from tensor.kl1_projection_simd.review import objdump_text, require
from tools.kl1.extract_image import image


def review(root):
    src = Path(__file__).with_name("sum.xpu")
    source_sha = sha256(src.read_bytes()).hexdigest()
    rows = {}
    builds = []
    for arm in ("cold-a", "cold-b"):
        artifacts = {ext: (root / arm / f"sum.{ext}").read_bytes() for ext in ("bin", "elf", "ll", "asm", "sections")}
        builds.append(artifacts)
        rows[arm] = {ext: sha256(data).hexdigest() for ext, data in artifacts.items()}
        log = (root / f"build-{arm}.log").read_text(encoding="utf-8-sig")
        require(f"{source_sha}  tensor/perf_residual/sum.xpu" in log, f"{arm}: source identity")
    for ext in builds[0]:
        norm = (lambda raw: objdump_text(raw, "sum")) if ext in ("asm", "sections") else bytes
        require(norm(builds[0][ext]) == norm(builds[1][ext]), f"{ext}: cold rebuild")
    blobs = builds[0]
    ir, asm, sections = (blobs[ext].decode() for ext in ("ll", "asm", "sections"))
    target = "k2rt_perf_residual_sum"
    sig = re.search(rf"define dso_local xpu_kernel void @{target}\((.*)\) local_", ir)
    require(sig and 'target triple = "xpu-baidu-none-gnu"' in ir and "p1:64:64" in ir, "target ABI")
    args = sig[1].split(", ")
    require(len(args) == 7 and all(a.startswith("float addrspace(1)*") for a in args[:5]) and
            all(a.startswith("i32 ") for a in args[5:]), "five pointers and two u32")
    require(len(re.findall(r"call void @llvm\.xpu\.vvadd_s\(", ir)) == 3 and len(re.findall(r"\bvvadd_s\b", asm)) == 3
            and '"unsafe-fp-math"="false"' in ir and not re.search(r"\b(?:fmul|fadd) fast\b", ir),
            "ordered vector add sites")
    reads = re.findall(r"call void @llvm\.xpu\.gm2lm\([^\n]*\) #\d+\n\s*call void @llvm\.xpu\.mfence", ir)
    writes = [line for line in ir.splitlines() if 'call void asm sideeffect "s_lm2gm' in line]
    require(len(reads) == 4 and len(writes) == 1 and "mfence" in writes[0], "fenced DMA sites")
    code = blobs["bin"]
    require(code == image(blobs["elf"]) and "<unknown>" not in asm and "RELOCATION RECORDS" not in sections and
            f"00000004 {target}:" in asm, "linked KERNEL payload")
    words = re.findall(r"(?m)^\s*([0-9a-f]+):\s*((?:[0-9a-f]{2} ){3}[0-9a-f]{2})", asm)
    require(len(words) * 4 == len(code) and all(int(pos, 16) == i * 4 and bytes.fromhex(word) == code[4*i:4*i+4]
                                             for i, (pos, word) in enumerate(words)), "decoded instruction coverage")
    frame = re.search(r"addi sp, sp, -(\d+)", asm)
    require(frame and 0 < int(frame[1]) < 16256, "local-memory frame")
    host = (root / "host-check.log").read_bytes()
    expected = []
    for size in (16, 272, 2048, 16384, 57344, 57360):
        chunks = (size + 255) // 256
        for terms in (3, 4):
            expected.append(f"elements={size} terms={terms} loads={chunks*terms} stores={chunks}")
    require(host.decode("utf-8-sig").splitlines() == expected, "complete host mock evidence")
    return dict(schema="k2rt-kl1-residual-sum-review/v1", symbol=target, pc=0, words=12,
                clusters=4, cores=16, stack_frame_bytes=int(frame[1]), payload_bytes=len(code),
                dma_read_sites=len(reads), dma_write_sites=len(writes), source_sha256=source_sha,
                host_sha256=sha256(host).hexdigest(), cold=rows, device_execution=False)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    (path / "review.json").write_text(json.dumps(review(path), indent=2) + "\n",
                                     encoding="ascii", newline="\n")
    print("K2RT_FUSED_RESIDUAL_SUM_COLD_BUILD_REVIEW_PASS")
