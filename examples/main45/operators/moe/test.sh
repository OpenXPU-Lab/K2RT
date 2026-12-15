#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 1 ]] || { echo 'usage: bash test.sh K2RT_ROOT' >&2; exit 2; }
root=$(realpath "$1")
here=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$here"
sha256sum -c sources.sha256
python3 -IB "$root/examples/main41/native/provider17/stage.py" "$root" "$tmp/provider"
cc=${CC:-cc}
cxx=${CXX:-c++}
"$cc" -std=c11 -Wall -Wextra -Werror -x c -fsyntax-only moe45.h
native=(-I"$root/examples/main45/native" -I"$tmp/provider/include" -I"$tmp/provider/backends/kl1/v04" -I"$root/include")
# Host-only shims. K2RT_ROWS12_HOST uses K2RT's own checked DMA implementation.
mkdir -p "$tmp/xpu/kernel"
: > "$tmp/xpu/kernel/cluster_header.h"
: > "$tmp/xpu/kernel/simd.h"
host=(-DK2RT_ROWS12_HOST -I"$tmp" -I"$root/tensor" -I"$root/tensor/kl1_rows12" -include "$here/host_ops.h")
for opt in 0 3; do
    flags=(-std=c++17 "-O$opt" -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off
           -fsanitize=undefined -fno-sanitize-recover=all)
    "$cxx" "${flags[@]}" "${native[@]}" moe45.cpp test_native.cpp -o "$tmp/native"
    "$tmp/native"
    objects=()
    for file in kl1_moe45_io/gather kl1_moe45_io/scatter kl1_iq3s_fold43/correction kl1_iq_finish45/finish; do
        entry=${file##*/}
        "$cxx" "${flags[@]}" "${host[@]}" -DENTRY="$entry" -x c++ -c "tensor/$file.xpu" -o "$tmp/$entry.o"
        objects+=("$tmp/$entry.o")
    done
    "$cxx" "${flags[@]}" "${host[@]}" test_kernels.cpp "${objects[@]}" -o "$tmp/kernels"
    "$tmp/kernels"
    printf 'MoE CPU simulation passed at -O%s with UBSan\n' "$opt"
done
