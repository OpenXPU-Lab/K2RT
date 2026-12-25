#!/usr/bin/env bash
# Offline source replay only; no XRE SDK is loaded.
set -euo pipefail
cd /src
source_dir=tensor/kl1_projection_simd
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -fPIC)
for variant in decode prefill prefill_packed; do
    decode=0
    panel=0
    [[ $variant != decode ]] || decode=1
    [[ $variant != prefill_packed ]] || panel=1
    g++ "${flags[@]}" -x c++ -DK2RT_SIMD_HOST -DSIMD_DECODE="$decode" -DSIMD_PACKED_X="$panel" \
        -DENTRY="simd_${variant}_worker" -c "$source_dir/projection.xpu" -o "$scratch/$variant.o"
done
g++ "${flags[@]}" -shared "$source_dir/host.cpp" "$scratch/"*.o -o "$scratch/simd.so"
g++ "${flags[@]}" -shared tensor/kl1_quant/host.cpp -o "$scratch/raw.so"
PYTHONPATH="/src${PYTHONPATH:+:$PYTHONPATH}" python3 -B -m tensor.kl1_projection_simd.host_check \
    "$scratch/simd.so" "$scratch/raw.so"
