#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build from the pinned XtDK source package inside a device-free environment.
set -euo pipefail
export LC_ALL=C
cd /src
source tools/kl1/build_kernel.sh
for run in a b; do
    (
        mkdir "/out/$run"
        init_kl1 /pkg/sdk.tgz
        build_kl1 k2rt_dense_q6k_q8k_m1 /dense/dense_q6k.xpu "/out/$run/dense_q6k"
    ) 2>&1 | tee "/out/$run.log"
done
for suffix in ll elf bin; do
    cmp "/out/a/dense_q6k.$suffix" "/out/b/dense_q6k.$suffix"
done
for suffix in asm sections; do
    cmp "/out/a/dense_q6k.$suffix" <(sed 's@^/out/b/dense_q6k.elf:@/out/a/dense_q6k.elf:@' "/out/b/dense_q6k.$suffix")
done
