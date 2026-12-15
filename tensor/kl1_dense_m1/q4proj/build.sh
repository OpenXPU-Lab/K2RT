#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
export LC_ALL=C
cd /src
source tools/kl1/build_kernel.sh
for run in a b; do
    (
        mkdir "/out/$run"
        init_kl1 /pkg/sdk.tgz
        build_kl1 k2rt41_q4k_m1 /q4/q4k_gdn.xpu "/out/$run/gdn_q4k" -I/src
    ) 2>&1 | tee "/out/$run.log"
done
for suffix in ll elf bin; do
    cmp "/out/a/gdn_q4k.$suffix" "/out/b/gdn_q4k.$suffix"
done
for suffix in asm sections; do
    cmp "/out/a/gdn_q4k.$suffix" <(sed 's@^/out/b/gdn_q4k.elf:@/out/a/gdn_q4k.elf:@' "/out/b/gdn_q4k.$suffix")
done
