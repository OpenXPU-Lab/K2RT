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
dir=tensor/kl1_encoder
sha256sum "$dir"/{build_tune.sh,short_tune.xpu,encode_tune.xpu,encode.xpu,contract.h}
build_kl1 k2rt_matrix_short_lean "$dir/short_tune.xpu" "$out/short-lean" -DK2RT_SHORT_RADIX=0
build_kl1 k2rt_matrix_short_radix "$dir/short_tune.xpu" "$out/short-radix" -DK2RT_SHORT_RADIX=1
build_kl1 k2rt_matrix_encode_lean "$dir/encode_tune.xpu" "$out/encode-lean" -DK2RT_SHORT_RADIX=0
build_kl1 k2rt_matrix_encode_radix "$dir/encode_tune.xpu" "$out/encode-radix" -DK2RT_SHORT_RADIX=1
