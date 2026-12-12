#!/usr/bin/env bash
# Build only. The resulting ELF and KERNEL images are never executed here.
set -euo pipefail
cd /src
out=$(cd "${2:?output directory}" && pwd)
here=tensor/readband/v02
source tools/kl1/build_kernel.sh
init_kl1 "${1:?toolchain archive}"
sha256sum "$here/"{build.sh,contract.h,quant_dot.xpu,hbm_sum.xpu}
python3 -B tensor/readband/pipeline/audit_xtdk.py \
    "$xtdk/lib/clang/10.0.1/include/xpu/kernel/cluster_memory.h" > "$out/xtdk-read-contract.json"
for quant in 0 4 8; do
    build_kl1 "k2rt_v02_quant$quant" "$here/quant_dot.xpu" "$out/quant$quant" "-DQUANT=$quant"
done
build_kl1 k2rt_v02_hbm_cyclic "$here/hbm_sum.xpu" "$out/hbm-cyclic" -DGROUP_CONTIGUOUS=0 -DSUM_CHAINS=4
build_kl1 k2rt_v02_hbm_contig "$here/hbm_sum.xpu" "$out/hbm-contig" -DGROUP_CONTIGUOUS=1 -DSUM_CHAINS=4
build_kl1 k2rt_v02_hbm_chain "$here/hbm_sum.xpu" "$out/hbm-chain" -DGROUP_CONTIGUOUS=0 -DSUM_CHAINS=1
