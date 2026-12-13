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
        build_kl1 k2rt_hpc_four_ew_product /src/tensor/kl1_hpc_four/product_ew.xpu "/out/$side/product_ew"
    ) 2>&1 | tee "/out/$side.txt"
done
for ext in elf bin ll; do cmp "/out/a/product_ew.$ext" "/out/b/product_ew.$ext"; done
cmp /out/a/product_ew.asm <(sed 's@^/out/b/product_ew.elf:@/out/a/product_ew.elf:@' /out/b/product_ew.asm)
