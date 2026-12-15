#!/usr/bin/env bash
# Source in the KL1 cross-compilation container. No device runtime is loaded.
set -euo pipefail
init_kl1() {
    local package=$1
    echo "ac883d6be8c1ecccb18a26a5ee2d62fac90b4b9556642ce65c147ca800f1ca7a  $package" | sha256sum -c -
    build_root=$(mktemp -d)
    tar -C "$build_root" -xzf "$package" source-package-v3/toolchain/xtdk source-package-v3/toolchain/emulation
    tools_dir="$build_root/source-package-v3/toolchain"
    xtdk="$tools_dir/xtdk"
    mkdir -p "$build_root/stubs/gnu"
    touch "$build_root/stubs/gnu/stubs-x32.h"
    export LD_LIBRARY_PATH="$xtdk/shlib:$xtdk/lib"
    flags=(-std=c++11 -O2 -ffp-contract=off -fno-builtin -fno-unroll-loops -mcpu=xpu --xpu-device-only
           -resource-dir "$xtdk/lib/clang/10.0.1" -I"$xtdk/lib/clang/10.0.1/include" -I"$build_root/stubs"
           -Wno-duplicate-decl-specifier)
    sha256sum "$xtdk/bin/"{clang-10,xpu-crt.xpu,xpu-kernel.t,lld,llvm-objdump}
}
xt_build_tool() {
    "$tools_dir/emulation/usr/bin/qemu-aarch64-static" -L "$tools_dir/emulation/usr/aarch64-linux-gnu" "$xtdk/bin/$1" "${@:2}"
}
build_kl1() {
    local entry=$1 src=$2 target=$3
    shift 3
    xt_build_tool clang-10 "${flags[@]}" -DKERNEL_ENTRY="$entry" -c "$xtdk/bin/xpu-crt.xpu" -o "$build_root/crt.o"
    xt_build_tool clang-10 "${flags[@]}" -DENTRY="$entry" "$@" -S -emit-llvm "$src" -o "$target.ll"
    xt_build_tool clang-10 -target xpu-baidu-none-gnu -mcpu=xpu -O2 -c -x ir "$target.ll" -o "$build_root/user.o"
    xt_build_tool lld -flavor gnu -gc-sections "$build_root/crt.o" "$build_root/user.o" "$xtdk/lib/linux/libclang_rt.builtins-xpu.a" \
      -T "$xtdk/bin/xpu-kernel.t" -o "$target.elf"
    xt_build_tool llvm-objdump -d "$target.elf" > "$target.asm"
    xt_build_tool llvm-objdump -r -h "$target.elf" > "$target.sections"
    python3 -B "$(dirname "${BASH_SOURCE[0]}")/extract_image.py" "$target.elf" "$target.bin"
    sha256sum "$target".{ll,elf,asm,sections,bin}
}
