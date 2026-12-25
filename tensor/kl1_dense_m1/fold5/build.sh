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
        build_kl1 k2rt41_q5k_fold_m1 /fold/fold_q5k.xpu "/out/$run/fold_q5k" -I/src
    ) 2>&1 | tee "/out/$run.log"
done
for suffix in ll elf bin; do
    cmp "/out/a/fold_q5k.$suffix" "/out/b/fold_q5k.$suffix"
done
for suffix in asm sections; do
    cmp "/out/a/fold_q5k.$suffix" <(sed 's@^/out/b/fold_q5k.elf:@/out/a/fold_q5k.elf:@' "/out/b/fold_q5k.$suffix")
done
