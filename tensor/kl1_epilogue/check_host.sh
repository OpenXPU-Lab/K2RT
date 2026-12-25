#!/usr/bin/env bash
set -euo pipefail
fixture=$(realpath "$1")
cd -- "$(dirname -- "$0")/../.."
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
dir=tensor/kl1_epilogue
flags=(-std=c++17 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror)
g++ "${flags[@]}" -DK2RT_V03_DMA_AUDIT -Dk2rt_v03_silu_mul=legacy_scalar -c tensor/kl1_ops/host.cpp -o "$scratch/legacy.o"
g++ "${flags[@]}" -DK2RT_EPILOGUE_HOST -DK2RT_EPILOGUE_VECTOR=0 -DENTRY=ep_scalar -c -x c++ "$dir/silu_mul.xpu" -o "$scratch/scalar.o"
g++ "${flags[@]}" -DK2RT_EPILOGUE_HOST -DK2RT_EPILOGUE_VECTOR=1 -DENTRY=ep_vector -c -x c++ "$dir/silu_mul.xpu" -o "$scratch/vector.o"
g++ "${flags[@]}" "$dir/replay.cpp" "$scratch/"{legacy,scalar,vector}.o -o "$scratch/check"
"$scratch/check" "$fixture"
