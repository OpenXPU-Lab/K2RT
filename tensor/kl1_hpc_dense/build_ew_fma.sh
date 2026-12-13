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
        build_kl1 k2rt_hpc_dense_ew_fma /src/tensor/kl1_hpc_dense/ew_fma.xpu "/out/$side/probe"
    ) 2>&1 | tee "/out/$side.txt"
done
for ext in elf bin ll; do cmp "/out/a/probe.$ext" "/out/b/probe.$ext"; done
cmp "/out/a/probe.asm" <(sed 's@^/out/b/probe.elf:@/out/a/probe.elf:@' /out/b/probe.asm)
