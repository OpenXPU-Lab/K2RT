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
        source_file=/src/tensor/kl1_hpc_simd/pack.xpu
        build_kl1 k2rt_hpc_simd_peak "$source_file" "/out/$variant/peak" -DK2RT_SIMD_PEAK
        build_kl1 k2rt_hpc_simd_scalar "$source_file" "/out/$variant/scalar"
        build_kl1 k2rt_hpc_simd_pack "$source_file" "/out/$variant/simd" -DK2RT_SIMD_BIAS
    ) 2>&1 | tee "/out/$variant.txt"
done
for image in peak scalar simd; do
    for ext in elf bin ll; do cmp "/out/a/$image.$ext" "/out/b/$image.$ext"; done
    cmp "/out/a/$image.asm" <(sed "s@^/out/b/$image.elf:@/out/a/$image.elf:@" "/out/b/$image.asm")
done
