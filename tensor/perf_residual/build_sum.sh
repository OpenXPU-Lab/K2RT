#!/usr/bin/env bash
set -euo pipefail
cd /src
out=$(realpath "$2")
source tools/kl1/build_kernel.sh
init_kl1 "$1"
trap 'rm -r -- "$build_root"' EXIT
src=tensor/perf_residual/sum.xpu
sha256sum "$src"
build_kl1 k2rt_perf_residual_sum "$src" "$out/sum"
