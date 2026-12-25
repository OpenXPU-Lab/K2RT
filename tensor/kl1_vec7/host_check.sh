#!/usr/bin/env bash
set -euo pipefail
cd /src
out=$(realpath "$1")
temp=$(mktemp -d)
trap 'rm -r -- "$temp"' EXIT
flags=(-O2 -std=c++17 -Wall -Wextra -Werror -ffp-contract=off -fno-strict-aliasing -x c++ -DK2RT_MATRIX_HOST)
g++ "${flags[@]}" -DENTRY=host_scan -DK2RT_MATRIX_MODE=1 tensor/kl1_encoder/encode.xpu -c -o "$temp/scan.o"
g++ "${flags[@]}" -DENTRY=host_vec_scan -DK2RT_VEC_SCAN=1 tensor/kl1_vec7/vec.xpu -c -o "$temp/vec_scan.o"
g++ "${flags[@]}" -DENTRY=host_control tensor/kl1_encoder/encode_triple.xpu -c -o "$temp/control.o"
g++ "${flags[@]}" -DENTRY=host_vec -DK2RT_VEC_SHORT=0 tensor/kl1_vec7/vec.xpu -c -o "$temp/vec.o"
g++ "${flags[@]}" -DENTRY=host_short -DK2RT_VEC_SHORT=1 tensor/kl1_vec7/vec.xpu -c -o "$temp/short.o"
test_flags=()
if [[ "${2:-}" = fix ]]; then
    awk '/^#if K2RT_VEC_SCAN/ {found=1; exit} {print} END {if (!found) exit 1}' \
        tensor/kl1_vec7/vec.xpu > "$temp/vec_helpers.xpu"
    g++ "${flags[@]}" -DENTRY=host_fix -I"$temp" -I/src/tensor/kl1_vec7 \
        tensor/kl1_vec7/deep_fix.xpu -c -o "$temp/fix.o"
    test_flags+=(-DK2RT_HOST_FIX)
fi
g++ -O2 -std=c++17 -Wall -Wextra -Werror -ffp-contract=off "${test_flags[@]}" \
    tensor/kl1_vec7/host_test.cpp "$temp/"*.o -o "$temp/host"
"$temp/host" | tee "$out/host-check.log"
