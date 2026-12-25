#!/usr/bin/env bash
set -euo pipefail
fixture=$(realpath "$1")
cd -- "$(dirname -- "$0")/../.."
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
dir=tensor/kl1_norm
flags=(-std=c++17 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror)
g++ "${flags[@]}" -DK2RT_V03_DMA_AUDIT -Dk2rt_v03_rms=old_rms -c tensor/kl1_ops/host.cpp -o "$scratch/old.o"
g++ "${flags[@]}" -DK2RT_NORM_HOST -DK2RT_NORM_VECTOR=0 -DENTRY=rms_scalar -c -x c++ "$dir/rms.xpu" -o "$scratch/scalar.o"
g++ "${flags[@]}" -DK2RT_NORM_HOST -DK2RT_NORM_VECTOR=1 -DENTRY=rms_vector -c -x c++ "$dir/rms.xpu" -o "$scratch/vector.o"
g++ "${flags[@]}" "$dir/replay.cpp" "$scratch/"{old,scalar,vector}.o -o "$scratch/check"
"$scratch/check" "$fixture"
