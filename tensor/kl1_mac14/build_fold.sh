#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd /src
source tools/kl1/build_kernel.sh
for side in a b; do
    (
        mkdir "/out/$side"
        init_kl1 /pkg/sdk.tgz
        trap 'rm -r -- "$build_root"' EXIT
        for name in product reduce; do
            build_kl1 "k2rt_mac14_fold_$name" "/src/tensor/kl1_mac14/${name}_fold.xpu" "/out/$side/$name"
        done
    ) 2>&1 | tee "/out/$side.txt"
done
for name in product reduce; do
    for ext in elf bin ll; do cmp "/out/a/$name.$ext" "/out/b/$name.$ext"; done
    cmp "/out/a/$name.asm" <(sed "s@^/out/b/$name.elf:@/out/a/$name.elf:@" "/out/b/$name.asm")
done
