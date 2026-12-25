#!/usr/bin/env bash
# Independent diagnostic images. Run in the same isolated /src build mount.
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
sha256sum "$dir"/{build_short_tune.sh,short_tune.xpu,encode.xpu,contract.h}
build_kl1 k2rt_matrix_short_lean "$dir/short_tune.xpu" "$out/lean" -DK2RT_SHORT_RADIX=0
build_kl1 k2rt_matrix_short_radix "$dir/short_tune.xpu" "$out/radix" -DK2RT_SHORT_RADIX=1
