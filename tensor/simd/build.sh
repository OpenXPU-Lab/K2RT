#!/usr/bin/env bash
# Build only. Supply the already extracted, pinned XtDK/emulation toolchain.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
tools=$(realpath "$1")
out=$(realpath "$2")
sdk="$tools/xtdk"
root="$tools/emulation/usr/aarch64-linux-gnu"
work=$(mktemp -d)
cd "$work"
mkdir -p stubs/gnu
touch stubs/gnu/stubs-x32.h
export LD_LIBRARY_PATH="$sdk/shlib:$sdk/lib"
xt(){ "$tools/emulation/usr/bin/qemu-aarch64-static" -L "$root" "$sdk/bin/$1" "${@:2}"; }
flags=(-std=c++11 -O2 -fno-builtin -mcpu=xpu --xpu-device-only -resource-dir "$sdk/lib/clang/10.0.1" -I"$sdk/lib/clang/10.0.1/include" -I"$PWD/stubs" -Wno-duplicate-decl-specifier)
xt clang-10 "${flags[@]}" -S -emit-llvm "$src/add.xpu" -o "$out/add.ll"
xt clang-10 -target xpu-baidu-none-gnu -mcpu=xpu -O2 -c -x ir "$out/add.ll" -o add.o
xt clang-10 "${flags[@]}" -DKERNEL_ENTRY=k2rt_simd_add256 -c "$sdk/bin/xpu-crt.xpu" -o crt.o
xt lld -flavor gnu -gc-sections crt.o add.o "$sdk/lib/linux/libclang_rt.builtins-xpu.a" -T "$sdk/bin/xpu-kernel.t" -o "$out/add.elf"
xt llvm-objdump -d add.o > "$out/add.asm"
python3 "$src/../../tools/kl1/extract_image.py" "$out/add.elf" "$out/add.bin"
sha256sum "$out"/add.{ll,elf,asm,bin}
python3 "$src/check_image.py" "$out"
