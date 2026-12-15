#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
source /src/tools/kl1/build_kernel.sh
for side in a b; do
    (
        mkdir "/out/$side"
        init_kl1 /pkg/sdk.tgz
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 k2rt41_hc_down_m1 /candidate/hc_down.xpu "/out/$side/hc_down" -I/src
    ) 2>&1 | tee "/out/$side.txt"
done
for ext in elf bin ll; do cmp "/out/a/hc_down.$ext" "/out/b/hc_down.$ext"; done
cmp "/out/a/hc_down.asm" <(sed 's@^/out/b/hc_down.elf:@/out/a/hc_down.elf:@' /out/b/hc_down.asm)
