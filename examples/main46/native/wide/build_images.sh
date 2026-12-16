#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 3 ]] || { echo 'usage: build_images.sh K2RT_ROOT SDK_TGZ NEW_OUT' >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
repo=$(realpath "$1")
sdk=$(realpath "$2")
src="$repo/examples/main45/operators/moe"
helper="$repo/tools/kl1/build_kernel.sh"
(
    cd "$src"
    awk '$2 ~ /^tensor\// { print }' sources.sha256 | sha256sum -c -
)
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
mkdir "$scratch/kl1_rows12"
cp "$repo/tensor/kl1_rows12/common.h" "$scratch/kl1_rows12/"
printf '%s  %s\n' a899493d0cc14b04b38a2f41eb0f55f28b56b6d107003512006bedfa028c864d "$scratch/kl1_rows12/common.h" | sha256sum -c -
cp -r "$src/tensor/." "$scratch/"
cp -r "$here/tensor/." "$scratch/"
mkdir -- "$3"
out=$(realpath "$3")

# The shared helper locates its extractor under /src in its usual container.
# Resolve only that path against the supplied checkout for an offline host build.
export K2RT46_EXTRACT="$repo/tools/kl1/extract_image.py"
grep -Fq '/src/tools/kl1/extract_image.py' "$helper"
sed 's@/src/tools/kl1/extract_image.py@"$K2RT46_EXTRACT"@g' "$helper" > "$scratch/build-helper.sh"
source "$scratch/build-helper.sh"
for side in a b; do
    mkdir "$out/$side"
    (
        init_kl1 "$sdk"
        trap 'rm -rf -- "$build_root"' EXIT
        build_kl1 k2rt_moe45_gather "$scratch/kl1_moe45_io/gather.xpu" "$out/$side/gather"
        build_kl1 k2rt_moe46_append "$scratch/append/gather.xpu" "$out/$side/append"
        for m in 8 16; do
            build_kl1 k2rt_moe46_mac_m"$m" "$scratch/mac$m/product.xpu" "$out/$side/mac$m"
            build_kl1 k2rt_iq3s_fold46b_m"$m" "$scratch/fold/correction.xpu" "$out/$side/fold$m" -DFOLD_ROWS="$m"
        done
        build_kl1 k2rt_moe45_scatter "$scratch/kl1_moe45_io/scatter.xpu" "$out/$side/scatter"
    ) 2>&1 | tee "$out/$side.txt"
done
for role in gather append mac8 mac16 fold8 fold16 scatter; do
    for ext in elf bin ll; do
        cmp "$out/a/$role.$ext" "$out/b/$role.$ext"
    done
done
python3 -IB "$here/loaders.py" "$out/a" "$out/loaders"
