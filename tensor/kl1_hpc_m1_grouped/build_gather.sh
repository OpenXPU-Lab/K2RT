#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd /src
source tools/kl1/build_kernel.sh
for side in a b; do
    (
        mkdir "/out/$side"
        init_kl1 /pkg/sdk.tgz
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 k2rt_hpc_m1_grouped_gather_product /src/tensor/kl1_hpc_m1_grouped/gather_product.xpu "/out/$side/product"
    ) 2>&1 | tee "/out/$side.txt"
done
for ext in elf bin ll; do cmp "/out/a/product.$ext" "/out/b/product.$ext"; done
cmp "/out/a/product.asm" <(sed 's@^/out/b/product.elf:@/out/a/product.elf:@' /out/b/product.asm)
