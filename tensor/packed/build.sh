#!/usr/bin/env bash
# Offline only. Arguments are unpacked toolchain and an existing output directory.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
tools=$(realpath "$1")
out=$(realpath "$2")
sdk="$tools/xtdk"
root="$tools/emulation/usr/aarch64-linux-gnu"
cd "$(mktemp -d)"
mkdir -p stubs/gnu
touch stubs/gnu/stubs-x32.h
export LD_LIBRARY_PATH="$sdk/shlib:$sdk/lib"
xt(){ "$tools/emulation/usr/bin/qemu-aarch64-static" -L "$root" "$sdk/bin/$1" "${@:2}"; }
flags=(-std=c++11 -O2 -ffp-contract=off -fno-builtin -mcpu=xpu --xpu-device-only -resource-dir "$sdk/lib/clang/10.0.1" -I"$sdk/lib/clang/10.0.1/include" -I"$PWD/stubs" -Wno-duplicate-decl-specifier)
sha256sum "$sdk/bin/clang-10" "$sdk/bin/xpu-crt.xpu" "$sdk/bin/xpu-kernel.t" "$sdk/bin/lld" "$src/project.xpu"
for name in ptq i4; do
    bits=1
    if [[ $name == i4 ]]; then bits=4; fi
    target="$out/$name"
    xt clang-10 "${flags[@]}" -DPACKED_BITS=$bits -S -emit-llvm "$src/project.xpu" -o "$target.ll"
    xt clang-10 -target xpu-baidu-none-gnu -mcpu=xpu -O2 -c -x ir "$target.ll" -o "$name.o"
    xt clang-10 "${flags[@]}" "-DKERNEL_ENTRY=k2rt_${name}32" -c "$sdk/bin/xpu-crt.xpu" -o crt.o
    xt lld -flavor gnu -gc-sections crt.o "$name.o" "$sdk/lib/linux/libclang_rt.builtins-xpu.a" -T "$sdk/bin/xpu-kernel.t" -o "$target.elf"
    xt llvm-objdump -d "$name.o" > "$target.asm"
    xt llvm-objdump -r -h "$target.elf" > "$target.sections"
    python3 "$src/../../tools/kl1/extract_image.py" "$target.elf" "$target.bin"
    sha256sum "$target".{ll,elf,asm,bin}
done
