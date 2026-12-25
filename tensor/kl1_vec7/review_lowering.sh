#!/usr/bin/env bash
# Offline compiler investigation. Emits textual assembly only.
set -euo pipefail
cd /src
archive=$(realpath "$1")
input=$(realpath "$2")
out=$(realpath "$3")
source tools/kl1/build_kernel.sh
init_kl1 "$archive"
trap 'rm -r -- "$build_root"' EXIT
echo "c7bc03e7514baa99cdf10ec8fce2be8f10fb29b0b087b3096c4c201599f8b26a  $input" | sha256sum -c -
test "$(grep -c ' = uitofp i32 %191 to float' "$input")" -eq 1
sed 's/ = uitofp i32 %191 to float/ = sitofp i32 %191 to float/' "$input" > "$build_root/signed-control.ll"
xt_build_tool clang-10 --version > "$out/compiler-version.txt"
for opt in O0 O2; do
    for mode in exact signed-control; do
        ir="$input"
        if [[ "$mode" = signed-control ]]; then ir="$build_root/signed-control.ll"; fi
        printf '%s\n' "clang-10 -target xpu-baidu-none-gnu -mcpu=xpu -$opt -S -x ir $mode"
        xt_build_tool clang-10 -target xpu-baidu-none-gnu -mcpu=xpu "-$opt" -S -x ir "$ir" \
            -o "$out/lowering-$mode-$opt.s"
    done
done
