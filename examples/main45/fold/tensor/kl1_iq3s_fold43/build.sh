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
        build_kl1 k2rt_iq3s_fold43_m1 /src/tensor/kl1_iq3s_fold43/correction.xpu "/out/$side/iq3_corr"
    ) 2>&1 | tee "/out/$side.txt"
done
for ext in elf bin ll; do cmp "/out/a/iq3_corr.$ext" "/out/b/iq3_corr.$ext"; done
cmp /out/a/iq3_corr.asm <(sed 's@^/out/b/iq3_corr.elf:@/out/a/iq3_corr.elf:@' /out/b/iq3_corr.asm)
