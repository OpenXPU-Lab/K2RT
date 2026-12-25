#!/usr/bin/env bash
set -euo pipefail
cd /src
out=$(realpath "$2")
source tools/kl1/build_kernel.sh
init_kl1 "$1"
trap 'rm -r -- "$build_root"' EXIT
src=tensor/perf_residual/activation_quant.xpu
sha256sum "$src"
build_kl1 k2rt_perf_xq_max "$src" "$out/max" -DK2RT_AQ_MODE=1
build_kl1 k2rt_perf_xq_high "$src" "$out/high" -DK2RT_AQ_MODE=2
build_kl1 k2rt_perf_xq_low "$src" "$out/low" -DK2RT_AQ_MODE=3
