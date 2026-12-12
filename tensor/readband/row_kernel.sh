#!/usr/bin/env bash
# Build-only. Run in the offline, device-free container with /src and /pkg read-only.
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
flags=(-std=c++11 -O2 -ffp-contract=off -fno-builtin -fno-unroll-loops -mcpu=xpu
       --xpu-device-only -resource-dir "$sdk/lib/clang/10.0.1"
       -I"$sdk/lib/clang/10.0.1/include" -I"$PWD/stubs" -Wno-duplicate-decl-specifier)
sha256sum "$sdk/bin/clang-10" "$sdk/bin/xpu-crt.xpu" "$sdk/bin/xpu-kernel.t" "$sdk/bin/lld" \
    "$sdk/bin/llvm-objdump" "$src/row_sum.xpu" "$src/row_kernel.sh"
xt clang-10 "${flags[@]}" -DKERNEL_ENTRY=k2rt_readband_row_sum -c "$sdk/bin/xpu-crt.xpu" -o crt.o
for variant in 2:1024:0 2:8192:0 4:1024:0 4:8192:0 8:1024:0 8:8192:0 4:8192:1; do
    IFS=: read -r cores tile sample <<< "$variant"
    target="/out/c${cores}-t${tile}"
    if [[ "$sample" == 1 ]]; then target+=-sample; fi
    echo "BUILD ${target##*/} READBAND_CORES=$cores READBAND_TILE_BYTES=$tile READBAND_SAMPLE_CONTROL=$sample"
    xt clang-10 "${flags[@]}" -DREADBAND_CORES="$cores" -DREADBAND_TILE_BYTES="$tile" \
        -DREADBAND_SAMPLE_CONTROL="$sample" -S -emit-llvm "$src/row_sum.xpu" -o "$target.ll"
    xt clang-10 -target xpu-baidu-none-gnu -mcpu=xpu -O2 -c -x ir "$target.ll" -o row.o
    xt lld -flavor gnu -gc-sections crt.o row.o "$sdk/lib/linux/libclang_rt.builtins-xpu.a" \
        -T "$sdk/bin/xpu-kernel.t" -o "$target.elf"
    xt llvm-objdump -d "$target.elf" > "$target.asm"
    xt llvm-objdump -r -h "$target.elf" > "$target.sections"
    python3 /src/tools/kl1/extract_image.py "$target.elf" "$target.bin"
    sha256sum "$target".{ll,elf,asm,sections,bin}
done
