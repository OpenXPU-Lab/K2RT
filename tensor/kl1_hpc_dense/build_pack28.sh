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
        build_kl1 k2rt_hpc_dense_pack28 /src/tensor/kl1_hpc_dense/pack28.xpu "/out/$side/pack"
    ) 2>&1 | tee "/out/$side.txt"
done
for ext in elf bin ll; do cmp "/out/a/pack.$ext" "/out/b/pack.$ext"; done
cmp "/out/a/pack.asm" <(sed 's@^/out/b/pack.elf:@/out/a/pack.elf:@' /out/b/pack.asm)
