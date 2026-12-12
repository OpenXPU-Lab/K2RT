#!/usr/bin/env bash
# Offline XtDK build. Arguments: frozen P3 archive and an empty output folder.
set -euo pipefail
pkg=$(realpath "$1")
out=$(realpath "$2")
src=$PWD
printf '%s  %s\n' ac883d6be8c1ecccb18a26a5ee2d62fac90b4b9556642ce65c147ca800f1ca7a "$pkg"|sha256sum -c -
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"
tar -xzf "$pkg" source-package-v3/toolchain/xtdk source-package-v3/toolchain/emulation
tools=$work/source-package-v3/toolchain
sdk=$tools/xtdk
root=$tools/emulation/usr/aarch64-linux-gnu
mkdir -p stubs/gnu
touch stubs/gnu/stubs-x32.h
export LD_LIBRARY_PATH="$sdk/shlib:$sdk/lib"
xt(){ "$tools/emulation/usr/bin/qemu-aarch64-static" -L "$root" "$sdk/bin/$1" "${@:2}"; }
resource=$sdk/lib/clang/10.0.1
flags=(-std=c++11 -O2 -ffp-contract=off -fno-builtin -mcpu=xpu --xpu-device-only -resource-dir "$resource" -I"$resource/include" -I"$work/stubs" -Wno-duplicate-decl-specifier)
target=$out/append
xpu_source=$src/tensor/bf16_gqa/append.xpu
xt clang-10 "${flags[@]}" -S -emit-llvm "$xpu_source" -o "$target.ll"
xt clang-10 -target xpu-baidu-none-gnu -mcpu=xpu -O2 -c -x ir "$target.ll" -o append.o
xt clang-10 "${flags[@]}" -DKERNEL_ENTRY=k2rt_bf16_kv_append -c "$sdk/bin/xpu-crt.xpu" -o crt.o
link=(-flavor gnu -gc-sections crt.o append.o "$sdk/lib/linux/libclang_rt.builtins-xpu.a" -T "$sdk/bin/xpu-kernel.t")
xt lld "${link[@]}" -o "$target.elf"
xt llvm-nm --defined-only -g "$target.elf" > "$target.symbols"
xt llvm-objdump -d append.o > "$target.asm"
xt llvm-objdump -r -h "$target.elf" > "$target.sections"
python3 -B "$src/tools/kl1/extract_image.py" "$target.elf" "$target.bin"
grep -Eq ' T k2rt_bf16_kv_append$' "$target.symbols"
grep -q 'gm2lm' "$target.asm"
grep -q 'lm2gm' "$target.asm"
printf '%s\n' "k2rt_bf16_kv_append" > "$target.entry"
sha256sum "$sdk/bin/"{clang-10,xpu-crt.xpu,xpu-kernel.t,lld,llvm-objdump} "$xpu_source" "$target".{ll,elf,asm,bin,entry}
wc -c "$target.bin"
