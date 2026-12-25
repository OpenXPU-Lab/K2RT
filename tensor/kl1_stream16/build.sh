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
        build_kl1 k2rt_stream16_pack /src/tensor/kl1_stream16/packed.xpu "/out/$side/pack"
        build_kl1 k2rt_stream16_product /src/tensor/kl1_stream16/product.xpu "/out/$side/product"
    ) 2>&1 | tee "/out/$side.txt"
done
for kind in pack product; do
    for ext in elf bin ll; do cmp "/out/a/$kind.$ext" "/out/b/$kind.$ext"; done
    cmp "/out/a/$kind.asm" <(sed "s@^/out/b/$kind.elf:@/out/a/$kind.elf:@" "/out/b/$kind.asm")
done
