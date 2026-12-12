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
        build_kl1 k2rt_rows12 /src/tensor/kl1_rows12/rows.xpu "/out/$side/rows"
        build_kl1 k2rt_gather12 /src/tensor/kl1_rows12/gather.xpu "/out/$side/gather"
    ) 2>&1 | tee "/out/$side.txt"
done
for kind in rows gather; do
    for ext in elf bin ll; do cmp "/out/a/$kind.$ext" "/out/b/$kind.$ext"; done
    cmp "/out/a/$kind.asm" <(sed "s@^/out/b/$kind.elf:@/out/a/$kind.elf:@" "/out/b/$kind.asm")
done
