#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd /src
source tools/kl1/build_kernel.sh
source_file=tensor/kl1_projection_perf/projection.xpu
for side in a b; do
    (
        mkdir "/out/$side"
        init_kl1 /pkg/sdk.tgz
        trap 'rm -r -- "$build_root"' EXIT
        sha256sum "$source_file" tensor/kl1_quant/contract.h
        for phase in decode prefill; do
            decode=0
            if [[ "$phase" == decode ]]; then decode=1; fi
            build_kl1 "k2rt_shared17_exact_$phase" "$source_file" "/out/$side/$phase" \
                -DSIMD_DECODE="$decode" -DK2RT_PERF_INTERLEAVE=1 -DK2RT_PERF_SPLIT_STREAM=1
        done
    ) 2>&1 | tee "/out/$side.txt"
done
