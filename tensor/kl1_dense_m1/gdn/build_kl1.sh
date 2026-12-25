#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
source /src/tools/kl1/build_kernel.sh
for side in a b; do
    (
        mkdir "/out/$side"
        init_kl1 /pkg/sdk.tgz
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 k2rt41_gdn_q5k_m1 /candidate/q5k_gdn.xpu "/out/$side/gdn_q5k" -I/src
    ) 2>&1 | tee "/out/$side.txt"
done
for ext in elf bin ll; do cmp "/out/a/gdn_q5k.$ext" "/out/b/gdn_q5k.$ext"; done
cmp /out/a/gdn_q5k.asm <(sed 's@^/out/b/gdn_q5k.elf:@/out/a/gdn_q5k.elf:@' /out/b/gdn_q5k.asm)
