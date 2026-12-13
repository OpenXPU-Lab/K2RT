#!/usr/bin/env bash
set -euo pipefail
cd /src
out=$(realpath "$2")
source tools/kl1/build_kernel.sh
init_kl1 "$1"
trap 'rm -r -- "$build_root"' EXIT
src=tensor/kl1_projection_perf/projection.xpu
sha256sum "$src" tensor/kl1_quant/contract.h
case "${3:-32}" in
    32) prefix=k2rt_perf_q8; group_flags=() ;;
    16) prefix=k2rt_perf_q8_narrow; group_flags=(-DK2RT_PERF_OUTPUT_ROWS=16) ;;
    s4) prefix=k2rt_perf_s4; group_flags=(-DK2RT_PERF_Q4=1 -DK2RT_PERF_INTERLEAVE=1) ;;
    interleave) prefix=k2rt_perf_q8_interleaved; group_flags=(-DK2RT_PERF_INTERLEAVE=1) ;;
    narrow_il) prefix=k2rt_perf_q8_narrow_il; group_flags=(-DK2RT_PERF_OUTPUT_ROWS=16 -DK2RT_PERF_INTERLEAVE=1) ;;
    bfcode) prefix=k2rt_perf_q8_bfcode; group_flags=(-DK2RT_PERF_BFCODE=1) ;;
    bf_il) prefix=k2rt_perf_q8_bf_il; group_flags=(-DK2RT_PERF_BFCODE=1 -DK2RT_PERF_INTERLEAVE=1) ;;
    *) exit 2 ;;
esac
build_kl1 "${prefix}_decode" "$src" "$out/decode" -DSIMD_DECODE=1 "${group_flags[@]}"
build_kl1 "${prefix}_prefill" "$src" "$out/prefill" -DSIMD_DECODE=0 "${group_flags[@]}"
