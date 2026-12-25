#!/usr/bin/env bash
set -euo pipefail
cd /src
src=tensor/kl1_projection_simd_v2
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -fPIC)
g++ "${flags[@]}" -x c++ -DK2RT_SIMD_HOST -DSIMD_DECODE=1 -DENTRY=simd_v2_decode_worker \
    -c "$src/projection.xpu" -o "$tmp/decode.o"
g++ "${flags[@]}" -x c++ -DK2RT_SIMD_HOST -DSIMD_DECODE=0 -DENTRY=simd_v2_prefill_worker \
    -c "$src/projection.xpu" -o "$tmp/prefill.o"
g++ "${flags[@]}" -shared "$src/host.cpp" "$tmp/"*.o -o "$tmp/replay.so"
PYTHONPATH="/src${PYTHONPATH:+:$PYTHONPATH}" python3 -B -m tensor.kl1_projection_simd_v2.host_check "$tmp/replay.so"
