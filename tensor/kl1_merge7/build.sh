#!/usr/bin/env bash
set -euo pipefail
cd /src
archive=$(realpath "${1:?SDK archive}")
out=$(realpath "${2:?existing output directory}")
code=tensor/kl1_merge7
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
g++ -std=c++17 -Wall -Wextra -Werror -O2 -ffp-contract=off -x c++ \
    -DK2RT_MERGE_HOST -DENTRY=merge_worker "$code/merge.xpu" "$code/host_test.cpp" -o "$tmp/merge-host"
"$tmp/merge-host" | tee "$out/host-check.log"
source tools/kl1/build_kernel.sh
for arm in a b; do
    (
        base="$out/cold-$arm"
        mkdir "$base"
        init_kl1 "$archive"
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 k2rt_merge_sum "$code/merge.xpu" "$base/merge"
    ) 2>&1 | tee "$out/build-$arm.log"
done
cmp "$out/cold-a/merge.bin" "$out/cold-b/merge.bin"
cmp "$out/cold-a/merge.elf" "$out/cold-b/merge.elf"
echo K2RT_MERGE7_COLD_BUILD_PASS
