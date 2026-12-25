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
        mkdir "$build_root/generated"
        awk '/^#if K2RT_VEC_SCAN/ {found=1; exit} {print} END {if (!found) exit 1}' \
            tensor/kl1_vec7/vec.xpu > "$build_root/generated/vec_helpers.xpu"
        build_kl1 k2rt_matrix_encode_triple_cluster_vec tensor/kl1_vec7/cluster.xpu "$d/cluster" \
            -I"$build_root/generated" -I/src/tensor/kl1_vec7
    ) 2>&1 | tee "$out/build-cluster-$arm.log"
done
cmp "$out/cold-a/cluster.bin" "$out/cold-b/cluster.bin"
cmp "$out/cold-a/cluster.elf" "$out/cold-b/cluster.elf"
