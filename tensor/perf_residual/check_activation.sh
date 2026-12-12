#!/usr/bin/env bash
set -euo pipefail
cd /src
src=tensor/perf_residual
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off)
index=0
for stage in max high low; do
    index=$((index+1))
    g++ "${flags[@]}" -x c++ -DK2RT_AQ_HOST -DK2RT_AQ_MODE="$index" -DENTRY="aq_$stage" \
        -c "$src/activation_quant.xpu" -o "$tmp/$stage.o"
done
g++ "${flags[@]}" "$src/activation_host.cpp" "$tmp/"*.o -o "$tmp/host"
"$tmp/host"
