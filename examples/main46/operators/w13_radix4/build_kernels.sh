#!/usr/bin/env bash
set -euo pipefail
cd /src
source tools/kl1/build_kernel.sh
for side in a b; do
    (
        mkdir "/out/$side"
        init_kl1 /pkg/sdk.tgz
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 k2rt46b_w13r4_qkvz_m1 /candidate/affine.xpu "/out/$side/qkvz" -DW13_K=2048 -DW13_N=12288
        build_kl1 k2rt46b_w13r4_out_m1 /candidate/affine.xpu "/out/$side/out" -DW13_K=4096 -DW13_N=2048
        build_kl1 k2rt46_encode_f32_q8k_w13_ew_m1 /src/examples/main46/operators/gdn46/encode.xpu "/out/$side/d46enc" -I/src
        build_kl1 k2rt46_encode_f32_w13_k4096 /src/examples/main46/operators/w13ew/encode.xpu "/out/$side/out4encode" -I/src
    ) 2>&1 | tee "/out/$side.txt"
done
for stem in qkvz out d46enc out4encode; do
    for ext in elf bin ll; do cmp "/out/a/$stem.$ext" "/out/b/$stem.$ext"; done
    cmp "/out/a/$stem.asm" <(sed "s@^/out/b/$stem.elf:@/out/a/$stem.elf:@" "/out/b/$stem.asm")
done

python3 -IB /candidate/check_asm.py /out
python3 -IB /candidate/check_schedule.py
python3 -IB /candidate/check_dma.py > /out/dma.json
python3 -IB /candidate/verify_link.py /src /out > /out/link.json
python3 -IB /candidate/verify_roles.py /src /out > /out/roles-checked.json
