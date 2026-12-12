#!/usr/bin/env bash
set -euo pipefail
cd /src
src=tensor/perf_residual
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off)
g++ "${flags[@]}" -x c++ -DK2RT_SUM_HOST -DENTRY=residual_sum_worker -c "$src/sum.xpu" -o "$tmp/sum.o"
g++ "${flags[@]}" "$src/sum_host.cpp" "$tmp/sum.o" -o "$tmp/sum-host"
"$tmp/sum-host"
