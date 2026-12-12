#!/usr/bin/env bash
set -euo pipefail
cd /src
source tools/kl1/build_kernel.sh
modes=(copy fdep fpar xdep xpar mix)
for arm in a b; do
    (
        mkdir "/out/$arm"
        init_kl1 /pkg/sdk.tgz
        trap 'rm -r -- "$build_root"' EXIT
        for mode in "${!modes[@]}"; do
            name=${modes[mode]}
            build_kl1 "k2rt_vec9_$name" /src/tensor/kl1_vector9/vector.xpu "/out/$arm/$name" "-DMODE=$mode"
        done
    ) 2>&1 | tee "/out/$arm.log"
done
for name in "${modes[@]}"; do
    for ext in bin elf; do cmp "/out/a/$name.$ext" "/out/b/$name.$ext"; done
    diff <(tail -n +3 "/out/a/$name.asm") <(tail -n +3 "/out/b/$name.asm")
done
