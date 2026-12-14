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
        build_kl1 k2rt_hpc_w13_act37_peak /src/tensor/kl1_hpc_w13_act37/act.xpu "/out/$side/w13_act_peak" -DACT_STAGE=0
        build_kl1 k2rt_hpc_w13_act37_main /src/tensor/kl1_hpc_w13_act37/act.xpu "/out/$side/w13_act_main" -DACT_STAGE=1
        build_kl1 k2rt_hpc_w13_act37_residual /src/tensor/kl1_hpc_w13_act37/act.xpu "/out/$side/w13_act_residual" -DACT_STAGE=2
    ) 2>&1 | tee "/out/$side.txt"
done
for stem in w13_act_peak w13_act_main w13_act_residual; do
    for extension in elf bin ll; do cmp "/out/a/$stem.$extension" "/out/b/$stem.$extension"; done
    cmp "/out/a/$stem.asm" <(sed "s@^/out/b/$stem.elf:@/out/a/$stem.elf:@" "/out/b/$stem.asm")
done
