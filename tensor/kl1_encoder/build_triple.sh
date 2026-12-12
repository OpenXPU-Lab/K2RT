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
sha256sum "$dir"/{build_triple.sh,encode_triple.xpu,sum_six.xpu,encode.xpu,contract.h}
build_kl1 k2rt_matrix_encode_triple "$dir/encode_triple.xpu" "$out/triple"
build_kl1 k2rt_matrix_sum_six "$dir/sum_six.xpu" "$out/six"
