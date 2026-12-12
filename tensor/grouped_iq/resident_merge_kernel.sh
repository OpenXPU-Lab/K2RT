#!/usr/bin/env bash
# Build and inspect the KL1 image in the pinned offline container. No launch.
set -euo pipefail
src=$PWD
echo 'ac883d6be8c1ecccb18a26a5ee2d62fac90b4b9556642ce65c147ca800f1ca7a  /pkg' | sha256sum -c -
cd /tmp
tar -xzf /pkg source-package-v3/toolchain/xtdk source-package-v3/toolchain/emulation
tools=$PWD/source-package-v3/toolchain
sdk=$tools/xtdk
root=$tools/emulation/usr/aarch64-linux-gnu
mkdir -p stubs/gnu
touch stubs/gnu/stubs-x32.h
export LD_LIBRARY_PATH="$sdk/shlib:$sdk/lib"
xt() { "$tools/emulation/usr/bin/qemu-aarch64-static" -L "$root" "$sdk/bin/$1" "${@:2}"; }
flags=(-std=c++11 -O2 -ffp-contract=off -fno-builtin -mcpu=xpu --xpu-device-only
       -resource-dir "$sdk/lib/clang/10.0.1" -I"$sdk/lib/clang/10.0.1/include"
       -I"$PWD/stubs" -I"$src/../../include" -Wno-duplicate-decl-specifier)
target=/out/expert-merge
sha256sum "$sdk/bin/clang-10" "$sdk/bin/xpu-crt.xpu" "$sdk/bin/xpu-kernel.t" "$sdk/bin/lld" \
    "$src"/resident_merge{.h,_impl.h,.xpu}
xt clang-10 "${flags[@]}" -Os -fno-unroll-loops -S -emit-llvm "$src/resident_merge.xpu" -o "$target.ll"
xt clang-10 -target xpu-baidu-none-gnu -mcpu=xpu -Os -c -x ir "$target.ll" -o merge.o
xt clang-10 "${flags[@]}" -DKERNEL_ENTRY=k2rt_expert_merge_f32_v1 -c "$sdk/bin/xpu-crt.xpu" -o crt.o
xt lld -flavor gnu -gc-sections crt.o merge.o "$sdk/lib/linux/libclang_rt.builtins-xpu.a" \
    -T "$sdk/bin/xpu-kernel.t" -o "$target.elf"
xt llvm-objdump -d merge.o > "$target.asm"
xt llvm-objdump -r -h "$target.elf" > "$target.sections"
python3 /src/tools/kl1/extract_image.py "$target.elf" "$target.bin"
sha256sum "$target".{ll,elf,asm,bin}
