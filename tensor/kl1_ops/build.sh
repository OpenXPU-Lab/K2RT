#!/usr/bin/env bash
set -euo pipefail
cd /src
out=$(cd "${2:?output directory}" && pwd)
here=tensor/kl1_ops
source tools/kl1/build_kernel.sh
init_kl1 "${1:?toolchain archive}"
trap 'rm -rf -- "$build_root"' EXIT
sha256sum "$here/"{build.sh,contract.h,ops.xpu}
headers="$xtdk/lib/clang/10.0.1/include/xpu/kernel"
sha256sum "$headers/"{cluster_header.h,cluster_memory.h}
python3 -B tensor/readband/pipeline/audit_xtdk.py "$headers/cluster_memory.h" > "$out/xtdk-read-contract.json"
names=(rms add silu_mul rope_q rope_k_append cache_append attention_scores causal_softmax attention_values)
for index in "${!names[@]}"; do
    name="${names[$index]}"
    build_kl1 "k2rt_v03_$name" "$here/ops.xpu" "$out/$name" "-DOP=$((1+index))"
done
