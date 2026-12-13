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
        build_kl1 k2rt_hpc_ew_broadcast /src/tensor/kl1_hpc_four/ew_probe.xpu "/out/$side/ew_broadcast"
    ) 2>&1 | tee "/out/$side.txt"
done
for ext in elf bin ll; do cmp "/out/a/ew_broadcast.$ext" "/out/b/ew_broadcast.$ext"; done
cmp /out/a/ew_broadcast.asm <(sed 's@^/out/b/ew_broadcast.elf:@/out/a/ew_broadcast.elf:@' /out/b/ew_broadcast.asm)
