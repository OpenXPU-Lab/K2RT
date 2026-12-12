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
dir=tensor/kl1_encode_one
sha256sum "$dir"/{build.sh,encode_one.xpu} tensor/kl1_encoder/{encode.xpu,contract.h}
build_kl1 k2rt_matrix_encode_one_stock "$dir/encode_one.xpu" "$out/stock" -DK2RT_ONE_ROUND_BITS=0
build_kl1 k2rt_matrix_encode_one_bits "$dir/encode_one.xpu" "$out/bits" -DK2RT_ONE_ROUND_BITS=1
