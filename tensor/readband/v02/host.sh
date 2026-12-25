#!/usr/bin/env bash
# Run only the x86-64 mock compiled from reviewed candidate source.
set -euo pipefail
cd /src/tensor/readband/v02
out=$(cd "${2:?output directory}" && pwd)
dir=$(mktemp -d)
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math)
if [ "${K2RT_SANITIZE:-0}" = 1 ]; then
    flags+=(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -no-pie)
fi
for quant in 0 4 8; do
    c++ "${flags[@]}" -include mock.h -x c++ -DENTRY="k2rt_v02_quant$quant" -DQUANT="$quant" \
        -c quant_dot.xpu -o "$dir/quant$quant.o"
done
for arm in cyclic contig chain; do
    contiguous=0
    chains=4
    if [ "$arm" = contig ]; then contiguous=1; fi
    if [ "$arm" = chain ]; then chains=1; fi
    c++ "${flags[@]}" -include mock.h -x c++ -DENTRY="k2rt_v02_hbm_$arm" \
        -DGROUP_CONTIGUOUS="$contiguous" -DSUM_CHAINS="$chains" -c hbm_sum.xpu -o "$dir/$arm.o"
done
c++ --version | head -n 1 >&2
c++ "${flags[@]}" host.cpp "$dir/"*.o -o "$dir/host"
"$dir/host" "${1:?fixture directory}" "$out" | tee "$out/host.jsonl"
