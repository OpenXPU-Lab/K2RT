#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd /src
source tools/kl1/build_kernel.sh
for variant in a b; do
    (
        mkdir "/out/$variant"
        init_kl1 /pkg/sdk.tgz
        trap 'rm -r -- "$build_root"' EXIT
        root=/src/tensor/kl1_hpc_attn_shards
        build_kl1 k2rt_hpc_shards_split "$root/split.xpu" "/out/$variant/split"
        build_kl1 k2rt_hpc_shards_merge "$root/merge.xpu" "/out/$variant/merge"
    ) 2>&1 | tee "/out/$variant.txt"
done
for image in split merge; do
    for ext in elf bin ll; do cmp "/out/a/$image.$ext" "/out/b/$image.$ext"; done
    cmp "/out/a/$image.asm" <(sed "s@^/out/b/$image.elf:@/out/a/$image.elf:@" "/out/b/$image.asm")
done
