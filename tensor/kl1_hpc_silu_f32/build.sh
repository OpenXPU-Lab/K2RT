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
        build_kl1 k2rt_hpc_silu_mul_f32 /src/tensor/kl1_hpc_silu_f32/silu_f32.xpu "/out/$side/silu_f32"
    ) 2>&1 | tee "/out/$side.txt"
done
for ext in elf bin ll; do cmp "/out/a/silu_f32.$ext" "/out/b/silu_f32.$ext"; done
cmp "/out/a/silu_f32.asm" <(sed 's@^/out/b/silu_f32.elf:@/out/a/silu_f32.elf:@' /out/b/silu_f32.asm)
