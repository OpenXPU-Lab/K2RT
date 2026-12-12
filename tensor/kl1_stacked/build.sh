#!/usr/bin/env bash
set -euo pipefail
cd /src
archive=$(realpath "${1:?SDK archive}")
out=$(realpath "${2:?existing output directory}")
here=tensor/kl1_stacked
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT

g++ -std=c++17 -Wall -Wextra -Werror -O2 -ffp-contract=off -x c++ \
    -DK2RT_STACKED_HOST -DENTRY=stacked_host_worker "$here/stacked.xpu" "$here/host_test.cpp" \
    -o "$tmp/stacked-host"
"$tmp/stacked-host" | tee "$out/host-check.log"

source tools/kl1/build_kernel.sh
for arm in a b; do
    (
        base="$out/cold-$arm"
        mkdir -p "$base"
        init_kl1 "$archive"
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 k2rt_stacked_sum "$here/stacked.xpu" "$base/stacked"
    ) 2>&1 | tee "$out/build-$arm.log"
done
cmp "$out/cold-a/stacked.bin" "$out/cold-b/stacked.bin"
cmp "$out/cold-a/stacked.elf" "$out/cold-b/stacked.elf"
