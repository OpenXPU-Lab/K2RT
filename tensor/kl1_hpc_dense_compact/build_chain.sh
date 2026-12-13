#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd /src
source tools/kl1/build_kernel.sh
source_dir=/src/tensor/kl1_hpc_dense_compact
for side in a b; do
    (
        mkdir "/out/$side"
        init_kl1 /pkg/sdk.tgz
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 k2rt_hpc_dense_compact_pack "$source_dir/pack_combo.xpu" "/out/$side/pack"
        build_kl1 k2rt_hpc_dense_compact_scaleadd_product "$source_dir/product_combo.xpu" "/out/$side/product"
        build_kl1 k2rt_hpc_dense_compact_finish "$source_dir/finish.xpu" "/out/$side/finish"
    ) 2>&1 | tee "/out/$side.txt"
done
for kernel in pack product finish; do
    for format in elf bin ll; do
        cmp "/out/a/$kernel.$format" "/out/b/$kernel.$format"
    done
    cmp "/out/a/$kernel.asm" <(sed "s@^/out/b/$kernel.elf:@/out/a/$kernel.elf:@" "/out/b/$kernel.asm")
done
