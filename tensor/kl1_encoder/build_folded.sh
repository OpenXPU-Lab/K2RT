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
sha256sum "$dir"/{build_folded.sh,folded_sum.xpu,contract.h}
build_kl1 k2rt_matrix_sum_folded "$dir/folded_sum.xpu" "$out/folded"
