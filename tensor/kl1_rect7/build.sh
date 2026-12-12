#!/usr/bin/env bash
set -euo pipefail
cd /src
archive=$(realpath "$1")
out=$(realpath "$2")
source tools/kl1/build_kernel.sh
for arm in a b; do
    (
        base="$out/cold-$arm"
        mkdir -p "$base"
        init_kl1 "$archive"
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 k2rt_rect_sum tensor/kl1_rect7/rect.xpu "$base/rect"
    ) 2>&1 | tee "$out/build-$arm.log"
done
cmp "$out/cold-a/rect.bin" "$out/cold-b/rect.bin"
cmp "$out/cold-a/rect.elf" "$out/cold-b/rect.elf"
g++ -std=c++17 -Wall -Wextra -Werror -O2 -ffp-contract=off -x c++ \
    -DK2RT_RECT_HOST -DENTRY=rect_host_worker tensor/kl1_rect7/rect.xpu tensor/kl1_rect7/host_test.cpp \
    -o /tmp/rect-host
/tmp/rect-host | tee "$out/host-check.log"
bash tensor/kl1_rect7/check_build.sh "$archive" "$out"
