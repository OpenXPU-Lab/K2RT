#!/usr/bin/env bash
set -euo pipefail
cd /src
src=tensor/kl1_projection_perf
base=tensor/kl1_projection_simd_v2
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -fPIC)
group=${1:-32}
candidate_flags=("-DK2RT_PERF_OUTPUT_ROWS=$group")
case "${2:-}" in
    interleave) candidate_flags+=(-DK2RT_PERF_INTERLEAVE=1) ;;
    bfcode) candidate_flags+=(-DK2RT_PERF_BFCODE=1) ;;
    bf_il) candidate_flags+=(-DK2RT_PERF_INTERLEAVE=1 -DK2RT_PERF_BFCODE=1) ;;
esac
for phase in decode prefill; do
    decode=0
    if [[ "$phase" == decode ]]; then decode=1; fi
    g++ "${flags[@]}" "${candidate_flags[@]}" -x c++ -DK2RT_SIMD_HOST -DSIMD_DECODE="$decode" -DENTRY="perf_${phase}_worker" \
        -c "$src/projection.xpu" -o "$tmp/perf-$phase.o"
    g++ "${flags[@]}" -x c++ -DK2RT_SIMD_HOST -DSIMD_DECODE="$decode" -DENTRY="simd_v2_${phase}_worker" \
        -c "$base/projection.xpu" -o "$tmp/v2-$phase.o"
done
g++ "${flags[@]}" "${candidate_flags[@]}" -shared "$src/host.cpp" "$base/host.cpp" "$tmp/"*.o -o "$tmp/replay.so"
PYTHONPATH="/src${PYTHONPATH:+:$PYTHONPATH}" python3 -B -m tensor.kl1_projection_perf.host_check "$tmp/replay.so" "$group" "${2:-}"
