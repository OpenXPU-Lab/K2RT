#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
flags=(-std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -DK2RT_MATRIX_HOST)
g++ "${flags[@]}" -DENTRY=matrix_scan -DK2RT_MATRIX_MODE=1 -c -x c++ encode.xpu -o "$scratch/scan.o"
g++ "${flags[@]}" -DENTRY=matrix_encode -DK2RT_MATRIX_MODE=2 -c -x c++ encode.xpu -o "$scratch/encode.o"
g++ "${flags[@]}" -DENTRY=matrix_short -DK2RT_SHORT_RADIX=0 -c -x c++ short_tune.xpu -o "$scratch/lean.o"
g++ "${flags[@]}" -DENTRY=matrix_short_radix -DK2RT_SHORT_RADIX=1 -c -x c++ short_tune.xpu -o "$scratch/radix.o"
g++ "${flags[@]}" -DENTRY=matrix_encode_lean -DK2RT_SHORT_RADIX=0 -c -x c++ encode_tune.xpu -o "$scratch/encode-lean.o"
g++ "${flags[@]}" -DENTRY=matrix_encode_radix -DK2RT_SHORT_RADIX=1 -c -x c++ encode_tune.xpu -o "$scratch/encode-radix.o"
g++ "${flags[@]}" -DENTRY=matrix_sum -c -x c++ sum.xpu -o "$scratch/sum.o"
g++ "${flags[@]}" host.cpp "$scratch/"{scan,encode,lean,sum}.o -o "$scratch/check_lean"
g++ "${flags[@]}" short_tune_host.cpp "$scratch/"{radix,scan,encode-lean,encode-radix}.o -o "$scratch/check_radix"
"$scratch/check_lean"
"$scratch/check_radix"
