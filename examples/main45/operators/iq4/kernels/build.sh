#!/usr/bin/env bash
set -euo pipefail
cd /src
source tools/kl1/build_kernel.sh
for side in a b; do
    (
        mkdir "/out/$side"
        init_kl1 /pkg/sdk.tgz
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 k2rt45_iq4_probe /src/probe.xpu "/out/$side/probe" -DRAW_PARTIAL=1
        build_kl1 k2rt45_iq4_activation /src/activation.xpu "/out/$side/activation"
        build_kl1 k2rt45_iq4_fold /src/fold.xpu "/out/$side/fold" -ffp-contract=off
    ) 2>&1 | tee "/out/$side.txt"
done
for stem in probe activation fold; do
    for ext in elf bin ll; do cmp "/out/a/$stem.$ext" "/out/b/$stem.$ext"; done
    cmp "/out/a/$stem.asm" <(sed "s@^/out/b/$stem.elf:@/out/a/$stem.elf:@" "/out/b/$stem.asm")
done
g++ -std=c++17 -O3 -g -Wall -Wextra -Werror -ffp-contract=off /src/fixtures.cpp -o /out/fixtures
