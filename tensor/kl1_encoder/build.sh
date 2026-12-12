#!/usr/bin/env bash
# Cross-compile on a Linux host from the frozen XtDK archive. No XRE is loaded.
set -euo pipefail
archive=$(realpath "$1")
out=$(realpath "$2")
cd -- "$(dirname -- "$0")/../.."
src=tensor/kl1_encoder
test -d "$out"
test -z "$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)"
source tools/kl1/build_kernel.sh
init_kl1 "$archive"
trap 'rm -r -- "$build_root"' EXIT
sha256sum "$src"/{build.sh,contract.h,encode.xpu,sum.xpu} tools/kl1/{build_kernel.sh,extract_image.py}

matrix_image() {
    local entry=$1 file=$2 target=$3
    shift 3
    xt_build_tool clang-10 "${flags[@]}" -DKERNEL_ENTRY="$entry" -c "$xtdk/bin/xpu-crt.xpu" -o "$build_root/crt.o"
    xt_build_tool clang-10 "${flags[@]}" -DENTRY="$entry" "$@" -S -emit-llvm "$file" -o "$target.ll"
    xt_build_tool clang-10 -target xpu-baidu-none-gnu -mcpu=xpu -O2 -c -x ir "$target.ll" -o "$build_root/user.o"
    xt_build_tool lld -flavor gnu -gc-sections "$build_root/crt.o" "$build_root/user.o" \
        "$xtdk/lib/linux/libclang_rt.builtins-xpu.a" -T "$xtdk/bin/xpu-kernel.t" -o "$target.elf"
    xt_build_tool llvm-objdump -d "$target.elf" > "$target.asm"
    xt_build_tool llvm-objdump -r -h "$target.elf" > "$target.sections"
    python3 -B tools/kl1/extract_image.py "$target.elf" "$target.bin"
    sha256sum "$target".{ll,elf,asm,sections,bin}
}

matrix_image k2rt_matrix_scan "$src/encode.xpu" "$out/scan" -DK2RT_MATRIX_MODE=1
matrix_image k2rt_matrix_encode "$src/encode.xpu" "$out/encode" -DK2RT_MATRIX_MODE=2
matrix_image k2rt_matrix_encode_short "$src/encode.xpu" "$out/short" -DK2RT_MATRIX_MODE=3
matrix_image k2rt_matrix_sum "$src/sum.xpu" "$out/sum"
