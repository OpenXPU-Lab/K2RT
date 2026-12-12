#!/usr/bin/env bash
set -euo pipefail
archive=$(realpath "$1")
out=$(realpath "$2")
cd /src
test -d "$out"
test -z "$(find "$out" -mindepth 1 -maxdepth 1 -print -quit)"
source tools/kl1/build_kernel.sh
init_kl1 "$archive"
trap 'rm -r -- "$build_root"' EXIT
src=tensor/kl1_epilogue
sha256sum "$src"/{build.sh,silu_mul.xpu}
build_kl1 k2rt_matrix_silu_scalar "$src/silu_mul.xpu" "$out/scalar" -DK2RT_EPILOGUE_VECTOR=0
build_kl1 k2rt_matrix_silu_vector "$src/silu_mul.xpu" "$out/vector" -DK2RT_EPILOGUE_VECTOR=1
