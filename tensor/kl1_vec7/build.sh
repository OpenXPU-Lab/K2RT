#!/usr/bin/env bash
set -euo pipefail
archive=$(realpath "$1")
out=$(realpath "$2")
cd /src
source tools/kl1/build_kernel.sh
for arm in a b; do
    (
        d="$out/cold-$arm"
        mkdir -p "$d"
        init_kl1 "$archive"
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 k2rt_matrix_scan_vec tensor/kl1_vec7/vec.xpu "$d/scan" -DK2RT_VEC_SCAN=1
        build_kl1 k2rt_matrix_encode_triple_vec tensor/kl1_vec7/vec.xpu "$d/vec" -DK2RT_VEC_SHORT=0
        build_kl1 k2rt_matrix_encode_triple_short_vec tensor/kl1_vec7/vec.xpu "$d/short" -DK2RT_VEC_SHORT=1
    ) 2>&1 | tee "$out/build-$arm.log"
done
for name in scan vec short; do
    cmp "$out/cold-a/$name.bin" "$out/cold-b/$name.bin"
    cmp "$out/cold-a/$name.elf" "$out/cold-b/$name.elf"
done
bash tensor/kl1_vec7/host_check.sh "$out"
