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
        source_file=/src/tensor/kl1_hpc_rms/rms_pack.xpu
        build_kl1 k2rt_hpc_rms_partial "$source_file" "/out/$variant/partial" -DK2RT_HPC_RMS_PARTIAL
        build_kl1 k2rt_hpc_rms_encode "$source_file" "/out/$variant/encode"
    ) 2>&1 | tee "/out/$variant.txt"
done
for image in partial encode; do
    for ext in elf bin ll; do cmp "/out/a/$image.$ext" "/out/b/$image.$ext"; done
    cmp "/out/a/$image.asm" <(sed "s@^/out/b/$image.elf:@/out/a/$image.elf:@" "/out/b/$image.asm")
done
