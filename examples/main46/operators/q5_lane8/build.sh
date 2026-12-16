#!/usr/bin/env bash
set -euo pipefail
cd /src
source tools/kl1/build_kernel.sh
for side in a b; do
    (
        mkdir "/out/$side"
        init_kl1 /pkg/sdk.tgz
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 k2rt46_gdn_q5_lane8_encode_m1 /src/encode.xpu "/out/$side/encode"
        build_kl1 k2rt46_gdn_q5_lane8_fuse_m1 /src/fold.xpu "/out/$side/fold"
        build_kl1 k2rt46_w8_q5_partial_m1 /src/partial.xpu "/out/$side/mac"
        build_kl1 k2rt46_gdn_recurrent_cmac_m1 /src/cmac.xpu "/out/$side/cmac"
        build_kl1 k2rt46_gdn_post_canonical_rms_m1 /src/rms.xpu "/out/$side/rms" -DGDN_POST=1
    ) 2>&1 | tee "/out/$side.txt"
done
for k in fold encode mac cmac rms; do for ext in elf bin ll; do cmp "/out/a/$k.$ext" "/out/b/$k.$ext"; done; done
