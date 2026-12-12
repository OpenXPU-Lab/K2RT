"""Audit the independent FP32 activation encoding target images and host mock."""
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from tensor.kl1_projection_simd.review import objdump_text, require
from tools.kl1.extract_image import image


def decode(root):
    source = sha256(Path(__file__).with_name("activation_quant.xpu").read_bytes()).hexdigest()
    for arm in ("a", "b"):
        log = (root / f"build-cold-{arm}.log").read_text(encoding="utf-8-sig")
        require(f"{source}  tensor/perf_residual/activation_quant.xpu" in log, f"{arm}: source SHA")
    records = {}
    contracts = {
        "max": (("float", "i32"), 1, 1, 1, 0),
        "high": (("float", "i32", "i8", "float", "i32", "float"), 2, 2, 4, 2),
        "low": (("float", "i32", "i8", "float"), 2, 2, 2, 2),
    }
    for phase, (pointers, scalars, reads, writes, divisions) in contracts.items():
        blobs, other = [{ext:(root / f"cold-{arm}" / f"{phase}.{ext}").read_bytes()
                         for ext in ("bin","elf","ll","asm","sections")} for arm in ("a","b")]
        for ext, data in blobs.items():
            normalize = (lambda raw: objdump_text(raw,phase)) if ext in ("asm","sections") else bytes
            require(normalize(data)==normalize(other[ext]),f"{phase}.{ext}: cold rebuild")
        ir, assembly, sections = (blobs[ext].decode() for ext in ("ll","asm","sections"))
        symbol = f"k2rt_perf_xq_{phase}"
        sig = re.search(rf"define dso_local xpu_kernel void @{symbol}\((.*)\) local_",ir)
        require(sig and 'target triple = "xpu-baidu-none-gnu"' in ir and "p1:64:64" in ir, f"{phase}: target")
        args = sig[1].split(", ")
        require(len(args) == len(pointers)+scalars and
                all(arg.startswith(dtype+" addrspace(1)*") for arg,dtype in zip(args,pointers)) and
                all(arg.startswith("i32 ") for arg in args[len(pointers):]),f"{phase}: ABI")
        dma_read = re.findall(r"call void @llvm\.xpu\.gm2lm\([^\n]*\) #\d+\n\s*call void @llvm\.xpu\.mfence",ir)
        dma_write = [line for line in ir.splitlines() if 'call void asm sideeffect "s_lm2gm' in line]
        require(len(dma_read)==reads and len(dma_write)==writes and all("mfence" in line for line in dma_write),
                f"{phase}: DMA fences")
        require(len(re.findall(r"\bfdiv float\b",ir)) == divisions and
                len(re.findall(r"\bdiv_s\b",assembly)) == divisions and '"unsafe-fp-math"="false"' in ir and
                not re.search(r"\b(?:fadd|fsub|fmul|fdiv) fast\b|@llvm\.f(?:ma|muladd)",ir),
                f"{phase}: FP32 arithmetic")
        code = blobs["bin"]
        require(code==image(blobs["elf"]) and "<unknown>" not in assembly and "RELOCATION RECORDS" not in sections and
                f"00000004 {symbol}:" in assembly, f"{phase}: linked KERNEL")
        words = re.findall(r"(?m)^\s*([0-9a-f]+):\s*((?:[0-9a-f]{2} ){3}[0-9a-f]{2})",assembly)
        require(len(words)*4==len(code) and all(int(pos,16)==i*4 and bytes.fromhex(word)==code[4*i:4*i+4]
                                             for i,(pos,word) in enumerate(words)),f"{phase}: instruction coverage")
        frame = re.search(r"addi sp, sp, -(\d+)",assembly)
        require(frame and 0<int(frame[1])<16256,f"{phase}: LM frame")
        records[phase] = dict(symbol=symbol,words=2*len(pointers)+scalars,pc=0,payload_bytes=len(code),
                              lm_bytes=int(frame[1]),dma_sites=[reads,writes],scalar_divide_sites=divisions,
                              sha256={ext:sha256(data).hexdigest() for ext,data in blobs.items()})
    host = (root / "host-check.log").read_bytes()
    require(host.decode("utf-8-sig").splitlines() == [
        f"logical={count} padded={(count+1023)//256*256} zeros={zeros}"
        for count in (64,2048,16512,57344) for zeros in (0,1)
    ],"host code and residual comparison")
    return dict(schema="k2rt-fp32-activation-qa/v1",source_sha256=source,host_sha256=sha256(host).hexdigest(),
                clusters=4,cores=16,kernels=records,device_execution=False)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    (root/"review.json").write_text(json.dumps(decode(root),indent=2)+"\n",encoding="ascii",newline="\n")
    print("K2RT_FP32_ACTIVATION_DUAL_COLD_REVIEW_PASS")
