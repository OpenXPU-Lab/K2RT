"""Compile a restricted, typed packed GEMV MLIR module to a KL1 image."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from compiler_ir import arithmetic, parse, require

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tools/kl1"))
from extract_image import image


def lower(p, transport):
    entry = r"^define dso_local xpu_kernel void @k2rt_packed\(" + \
        ", ".join([r"i32 addrspace\(1\)\* %\d+"] * 3) + r"\)"
    require('target triple = "xpu-baidu-none-gnu"' in transport and
            re.search(entry, transport, re.M), "KL1 entry ABI")
    reads = re.findall(r"call void @llvm.xpu.gm2lm\([^\n]+i32 0, i32 (\d+)\)", transport)
    writes = re.findall(r'call void asm sideeffect "s_lm2gm [^\n]+?\(i32 (\d+),', transport)
    require(reads == [str(128*p.tile), str(p.tile_dma)] and writes == ["64"], "DMA sizes")
    require(transport.count("call void @project(") == 1, "unexpected call count")
    pattern = r"(?m)^declare (?:(?:dso_local|hidden) )?void @project\(i32\*, i32\*, i32\*\)[^\n]*$"
    target, n = re.subn(pattern, lambda _: arithmetic(p).replace(
        "define void @project", "define internal void @project"), transport)
    require(n == 1, "local arithmetic ABI")
    return target


def build(p, tools, out, work):
    sdk = tools/"xtdk"
    emu = tools/"emulation/usr"
    env = dict(os.environ, LD_LIBRARY_PATH=f"{sdk}/shlib:{sdk}/lib")

    def xt(binary, *args):
        cmd = [emu/"bin/qemu-aarch64-static", "-L", emu/"aarch64-linux-gnu", sdk/"bin"/binary]
        return subprocess.run(cmd+list(args), cwd=work, env=env, check=True,
                              stdout=subprocess.PIPE).stdout

    (work/"gnu").mkdir()
    (work/"gnu/stubs-x32.h").touch()
    resource = sdk/"lib/clang/10.0.1"
    flags = ["-std=c++11", "-O2", "-fno-builtin", "-ffp-contract=off", "--xpu-device-only",
             "-resource-dir", resource, "-I"+str(resource/"include"), "-I"+str(work),
             "-Wno-duplicate-decl-specifier"]
    xt("clang-10", *flags, f"-DTILE_GROUPS={p.tile}", f"-DBLOCK_WORDS={p.block//4}",
       f"-DTILES={p.k//(128*p.tile)}", f"-DDMA_WORDS={p.tile_dma//4}", "-S", "-emit-llvm",
       HERE/"transport.xpu", "-o", out/"transport.ll")
    target = lower(p, (out/"transport.ll").read_text())
    (out/"target.ll").write_text(target)
    xt("clang-10", "-target", "xpu-baidu-none-gnu", "-mcpu=xpu", "-O2", "-ffp-contract=off",
       "-c", "-x", "ir", out/"target.ll", "-o", "kernel.o")
    xt("clang-10", *flags, "-DKERNEL_ENTRY=k2rt_packed", "-c", sdk/"bin/xpu-crt.xpu",
       "-o", "crt.o")
    xt("lld", "-flavor", "gnu", "-gc-sections", "crt.o", "kernel.o",
       sdk/"lib/linux/libclang_rt.builtins-xpu.a", "-T", sdk/"bin/xpu-kernel.t",
       "-o", out/"kernel.elf")
    (out/"kernel.asm").write_bytes(xt("llvm-objdump", "-d", "kernel.o"))
    code = image((out/"kernel.elf").read_bytes())
    require(len(code) <= 16384, "code extent")
    (out/"kernel.bin").write_bytes(code)


def emit(data, out, toolchain):
    p = parse(data.decode())
    out.mkdir(parents=True, exist_ok=False)
    (out/"source.mlir").write_bytes(data)
    (out/"arithmetic.ll").write_text(arithmetic(p))
    if toolchain:
        with tempfile.TemporaryDirectory() as tmp:
            build(p, toolchain.resolve(), out, Path(tmp))
    plan = p.schedule()
    plan["sha256"] = {f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                      for f in sorted(out.iterdir())}
    (out/"plan.json").write_text(json.dumps(plan, indent=2)+"\n")
    print(json.dumps(plan), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--toolchain", type=Path, help="unpacked XtDK and emulation root")
    cli.add_argument("--placement", type=Path,
                     help="use a GGUF directory as input with its checked placement plan")
    args = cli.parse_args()
    data = args.input.read_bytes()
    out = args.out.resolve()
    if not args.placement:
        emit(data, out, args.toolchain)
        return
    from catalog_import import projections
    meta = json.loads(data)
    placement = args.placement.read_bytes()
    sources, bindings = projections(meta, json.loads(placement))
    out.mkdir(parents=True, exist_ok=False)
    for name, source in sources.items():
        emit(source.encode(), out/name, args.toolchain)
    index = dict(catalog_sha256=hashlib.sha256(data).hexdigest(),
                 placement_sha256=hashlib.sha256(placement).hexdigest(),
                 header_sha256=meta["header_sha256"], launch_approved=False,
                 requires_external_hadamard_and_activation_quantization=True,
                 projections=bindings)
    (out/"bindings.json").write_text(json.dumps(index,indent=2)+"\n")


if __name__ == "__main__":
    main()
