#!/bin/bash
set -euo pipefail
cd /src
source tools/kl1/build_kernel.sh
for side in a b; do
    (
        mkdir "/out/$side"
        init_kl1 /pkg/sdk.tgz
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 k2rt46_iq4_w8_ew_m1 /src/ew.xpu "/out/$side/ew"
    ) 2>&1 | tee "/out/$side.txt"
done
for ext in elf bin ll; do cmp "/out/a/ew.$ext" "/out/b/ew.$ext"; done
cmp "/out/a/ew.asm" <(sed "s@^/out/b/ew.elf:@/out/a/ew.elf:@" "/out/b/ew.asm")
