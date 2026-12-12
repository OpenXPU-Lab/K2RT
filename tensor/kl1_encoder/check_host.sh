#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
flags=(-std=c++17 -O2 -ffp-contract=off -Wall -Wextra -Werror -DK2RT_MATRIX_HOST)
objects=()
for variant in scan encode short; do
    mode=$((${#objects[@]} + 1))
    c++ "${flags[@]}" -DENTRY="matrix_$variant" -DK2RT_MATRIX_MODE="$mode" -c -x c++ encode.xpu -o "$scratch/$variant.o"
    objects+=("$scratch/$variant.o")
done
c++ "${flags[@]}" -DENTRY=matrix_sum -c -x c++ sum.xpu -o "$scratch/sum.o"
c++ "${flags[@]}" host.cpp "${objects[@]}" "$scratch/sum.o" -o "$scratch/check"
"$scratch/check"
