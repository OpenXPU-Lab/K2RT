#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd /src
src=tensor/kl1_projection_perf
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -DK2RT_PERF_INTERLEAVE=1 -DK2RT_PERF_OUTPUT_ROWS=32)
for phase in decode prefill; do
    decode=0
    if [[ "$phase" == decode ]]; then decode=1; fi
    for state in original shared; do
        split=0
        if [[ "$state" == shared ]]; then split=1; fi
        g++ "${flags[@]}" -x c++ -DK2RT_SIMD_HOST -DSIMD_DECODE="$decode" -DK2RT_PERF_SPLIT_STREAM="$split" \
            -DENTRY="${state}_$phase" -c "$src/projection.xpu" -o "$tmp/$state-$phase.o"
    done
done
g++ "${flags[@]}" "$src/shared17_host.cpp" "$tmp/"*.o -o "$tmp/shared17"
"$tmp/shared17"
printf '%s\n' 'Ordered shared SIMD prefill and decode matched the original FP32 bytes.'
