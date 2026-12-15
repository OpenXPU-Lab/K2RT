#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export LC_ALL=C
source /src/tools/kl1/build_kernel.sh
for side in a b; do
    (
        mkdir "/out/$side"
        init_kl1 /pkg/sdk.tgz
        build_kl1 k2rt41_bf16_m1 /candidate/bf16_m1.xpu "/out/$side/bf16_m1" -I/src
    ) 2>&1 | tee "/out/$side.log"
done
for ext in elf bin ll; do cmp "/out/a/bf16_m1.$ext" "/out/b/bf16_m1.$ext"; done
cmp /out/a/bf16_m1.asm <(sed 's@^/out/b/bf16_m1.elf:@/out/a/bf16_m1.elf:@' /out/b/bf16_m1.asm)
