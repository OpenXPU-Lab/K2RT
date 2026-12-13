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
        source_file=/src/examples/reuse13/flash15/residual.xpu
        build_kl1 k2rt_residual15_pack "$source_file" "/out/$side/residual_pack" -DRESIDUAL15_PACK
        build_kl1 k2rt_residual15_merge "$source_file" "/out/$side/residual_merge"
    ) 2>&1 | tee "/out/$side.txt"
done
for kind in residual_pack residual_merge; do
    for ext in elf bin ll; do cmp "/out/a/$kind.$ext" "/out/b/$kind.$ext"; done
    cmp "/out/a/$kind.asm" <(sed "s@^/out/b/$kind.elf:@/out/a/$kind.elf:@" "/out/b/$kind.asm")
done
