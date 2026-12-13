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
        root=/src/tensor/kl1_hpc_attn_dot
        build_kl1 k2rt_hpc_dot_exact "$root/dot.xpu" "/out/$variant/dot"
        build_kl1 k2rt_hpc_dot_vector "$root/dot.xpu" "/out/$variant/dot8" -DK2RT_ATTN_DOT8
        build_kl1 k2rt_hpc_merge_vector "$root/merge.xpu" "/out/$variant/merge"
    ) 2>&1 | tee "/out/$variant.txt"
done
for image in dot dot8 merge; do
    for ext in elf bin ll; do cmp "/out/a/$image.$ext" "/out/b/$image.$ext"; done
    cmp "/out/a/$image.asm" <(sed "s@^/out/b/$image.elf:@/out/a/$image.elf:@" "/out/b/$image.asm")
done
