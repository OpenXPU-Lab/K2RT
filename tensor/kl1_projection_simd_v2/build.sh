#!/usr/bin/env bash
set -euo pipefail
cd /src
out=$(realpath "$2")
source tools/kl1/build_kernel.sh
init_kl1 "$1"
trap 'rm -r -- "$build_root"' EXIT
src=tensor/kl1_projection_simd_v2/projection.xpu
sha256sum "$src" tensor/kl1_quant/contract.h
build_kl1 k2rt_v04_q8_simd_v2_decode "$src" "$out/decode" -DSIMD_DECODE=1
build_kl1 k2rt_v04_q8_simd_v2_prefill "$src" "$out/prefill" -DSIMD_DECODE=0
