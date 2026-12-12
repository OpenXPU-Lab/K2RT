#!/usr/bin/env bash
set -euo pipefail
cd /src
temp=$(mktemp -d)
trap 'rm -r -- "$temp"' EXIT
src=tensor/perf_controls
base=tensor/kl1_projection_simd_v2/projection.xpu
python3 -B "$src/generate.py" "$base" "$temp/projection.xpu"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-unroll-loops -I"/src/$src")
for phase in decode prefill; do
    decode=0
    [[ $phase != decode ]] || decode=1
    g++ "${flags[@]}" -x c++ -DK2RT_SIMD_HOST -DSIMD_DECODE="$decode" -DENTRY=k2rt_v04_q8_simd_v2_"$phase" \
        -c "$base" -o "$temp/$phase.o"
    for kind in workers16 workers32 reuse decoded dup; do
        cores=16 reuse=0 decoded=0 dup=0
        case $kind in
            workers16) cores=4 ;;
            workers32) cores=8 ;;
            reuse) reuse=1 ;;
            decoded) decoded=1 ;;
            dup) dup=1 ;;
        esac
        entry="${phase}_${kind}"
        g++ "${flags[@]}" -x c++ -DK2RT_SIMD_HOST -DENTRY=k2rt_ctl_"$entry" -DSIMD_DECODE="$decode" \
            -DPERF_CORES="$cores" -DPERF_REUSE="$reuse" -DPERF_DECODED="$decoded" -DPERF_DUP="$dup" \
            -c "$temp/projection.xpu" -o "$temp/$entry.o"
    done
done
g++ "${flags[@]}" "$src/host_check.cpp" "$temp/"*.o -o "$temp/controls-host"
"$temp/controls-host"
