#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd /src
source tools/kl1/build_kernel.sh
for variant in a b; do
    (
        mkdir "/out/$variant"
        init_kl1 /pkg/sdk.tgz
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 k2rt_block8 /src/tensor/kl1_reduce11/shared.xpu "/out/$variant/block"
    ) 2>&1 | tee "/out/$variant.txt"
done
for kind in elf bin ll; do cmp "/out/a/block.$kind" "/out/b/block.$kind"; done
cmp /out/a/block.asm <(sed 's@^/out/b/block.elf:@/out/a/block.elf:@' /out/b/block.asm)
