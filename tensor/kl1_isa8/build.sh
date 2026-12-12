#!/usr/bin/env bash
set -euo pipefail
cd /src
archive=$(realpath "$1")
out=$(realpath "$2")
source /src/tools/kl1/build_kernel.sh
for arm in a b; do
    (
        base="$out/cold-$arm"
        mkdir -p "$base"
        init_kl1 "$archive"
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 k2rt_isa8_absmax_broadcast /isa8/typed_reduce.xpu "$base/reduce"
    ) 2>&1 | tee "$out/build-$arm.log"
done
cmp "$out/cold-a/reduce.elf" "$out/cold-b/reduce.elf"
cmp "$out/cold-a/reduce.bin" "$out/cold-b/reduce.bin"
temp=$(mktemp -d)
trap 'rm -r -- "$temp"' EXIT
g++ -O2 -std=c++20 -Wall -Wextra -Werror -pthread -x c++ \
    -DK2RT_ISA8_HOST -DENTRY=isa8_host_reduce /isa8/typed_reduce.xpu /isa8/typed_test.cpp -o "$temp/host"
"$temp/host" | tee "$out/typed-host.log"
