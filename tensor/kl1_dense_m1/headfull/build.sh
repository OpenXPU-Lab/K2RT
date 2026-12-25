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
        build_kl1 k2rt41_q6k_head_m1 /head/head_q6k.xpu "/out/$run/head_q6k"
    ) 2>&1 | tee "/out/$run.log"
done
for suffix in ll elf bin; do
    cmp "/out/a/head_q6k.$suffix" "/out/b/head_q6k.$suffix"
done
for suffix in asm sections; do
    cmp "/out/a/head_q6k.$suffix" <(sed 's@^/out/b/head_q6k.elf:@/out/a/head_q6k.elf:@' "/out/b/head_q6k.$suffix")
done
