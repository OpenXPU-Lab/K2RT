#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
source /src/tools/kl1/build_kernel.sh
for side in a b; do
    (
        mkdir "/out/$side"
        init_kl1 /pkg/sdk.tgz
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 k2rt41_q8_0_m1 /candidate/q8_m1.xpu "/out/$side/q8_m1" -I/src
    ) 2>&1 | tee "/out/$side.txt"
done
for ext in elf bin ll; do cmp "/out/a/q8_m1.$ext" "/out/b/q8_m1.$ext"; done
cmp "/out/a/q8_m1.asm" <(sed 's@^/out/b/q8_m1.elf:@/out/a/q8_m1.elf:@' /out/b/q8_m1.asm)
