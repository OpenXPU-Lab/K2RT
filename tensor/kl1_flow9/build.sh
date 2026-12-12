#!/bin/bash
set -euo pipefail
cd /src
source tools/kl1/build_kernel.sh
for variant in a b; do
    (
        mkdir "/out/$variant"
        init_kl1 /pkg/sdk.tgz
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 k2rt_block8 /src/tensor/kl1_flow9/stages.xpu "/out/$variant/block"
    ) 2>&1 | tee "/out/$variant.txt"
done
for kind in elf bin ll; do cmp "/out/a/block.$kind" "/out/b/block.$kind"; done
# The two objdump banners contain distinct absolute input paths.
cmp /out/a/block.asm <(sed 's@^/out/b/block.elf:@/out/a/block.elf:@' /out/b/block.asm)
