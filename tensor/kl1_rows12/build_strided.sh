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
        build_kl1 k2rt_strided12 /src/tensor/kl1_rows12/strided.xpu "/out/$side/strided"
    ) 2>&1 | tee "/out/$side.txt"
done
for ext in elf bin ll; do cmp "/out/a/strided.$ext" "/out/b/strided.$ext"; done
cmp /out/a/strided.asm <(sed 's@^/out/b/strided.elf:@/out/a/strided.elf:@' /out/b/strided.asm)
