#!/usr/bin/env bash
# Offline XTDK build only. Do not install or load a device runtime.
set -euo pipefail
cd /src
out=$(cd "${2:?output path}" && pwd)
here=tensor/kl1_quant
source tools/kl1/build_kernel.sh
init_kl1 "${1:?locked toolchain archive}"
trap 'rm -rf -- "$build_root"' EXIT
sha256sum "$here/"{build.sh,contract.h,embedding.xpu,projection.xpu}
python3 -B tensor/readband/pipeline/audit_xtdk.py \
    "$xtdk/lib/clang/10.0.1/include/xpu/kernel/cluster_memory.h" > "$out/xtdk-read-contract.json"
build_kl1 k2rt_v03_embed_q8 "$here/embedding.xpu" "$out/embed_q8"
for quant in 8 4; do
    build_kl1 "k2rt_v03_gemv_q$quant" "$here/projection.xpu" "$out/gemv_q$quant" "-DQUANT=$quant" -DBATCHED=0
    build_kl1 "k2rt_v03_gemm_q$quant" "$here/projection.xpu" "$out/gemm_q$quant" "-DQUANT=$quant" -DBATCHED=1
done
build_kl1 k2rt_v03_gemv_q8_full "$here/projection.xpu" "$out/gemv_q8_full" -DQUANT=8 -DBATCHED=0 -DK2RT_ACTIVE_CORES=16
build_kl1 k2rt_v03_gemm_q8_full "$here/projection.xpu" "$out/gemm_q8_full" -DQUANT=8 -DBATCHED=1 -DK2RT_ACTIVE_CORES=16
