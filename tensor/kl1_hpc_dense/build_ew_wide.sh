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
        build_kl1 k2rt_hpc_dense_ew_wide /src/tensor/kl1_hpc_dense/ew_wide.xpu "/out/$side/ew_wide"
    ) 2>&1 | tee "/out/$side.txt"
done
for ext in elf bin ll; do cmp "/out/a/ew_wide.$ext" "/out/b/ew_wide.$ext"; done
cmp /out/a/ew_wide.asm <(sed 's@^/out/b/ew_wide.elf:@/out/a/ew_wide.elf:@' /out/b/ew_wide.asm)
