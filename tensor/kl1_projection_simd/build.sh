#!/usr/bin/env bash
# Offline XPU1 device build using the pinned v0.3 XtDK toolchain.
set -euo pipefail
cd /src
out=$(realpath "$2")
source tools/kl1/build_kernel.sh
init_kl1 "$1"
trap 'rm -r -- "$build_root"' EXIT
source_dir=tensor/kl1_projection_simd
sha256sum "$source_dir"/{build.sh,projection.xpu} tensor/kl1_quant/contract.h
build_kl1 k2rt_v04_q8_simd_decode "$source_dir/projection.xpu" "$out/decode" -DSIMD_DECODE=1
build_kl1 k2rt_v04_q8_simd_prefill "$source_dir/projection.xpu" "$out/prefill" -DSIMD_DECODE=0
build_kl1 k2rt_v04_q8_simd_prefill_packed "$source_dir/projection.xpu" "$out/prefill_packed" -DSIMD_DECODE=0 -DSIMD_PACKED_X=1
