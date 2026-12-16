#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 3 ]] || { echo 'usage: bash build_images.sh K2RT_ROOT SDK_TGZ NEW_OUT' >&2; exit 2; }
root=$(realpath "$1")
sdk=$(realpath "$2")
here=$(cd "$(dirname "$0")" && pwd)
mkdir "$3"
out=$(realpath "$3")
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
mkdir "$tmp/cl" "$tmp/kl1_rows12"
cp "$here"/{encode,epi}.xpu "$tmp/cl/"
cp "$root/tensor/kl1_rows12/common.h" "$tmp/kl1_rows12/"
stream="$root/examples/main45/operators/dense/w8stream/stream.xpu"
echo "2a51a28c1efcedc4032817c8649bd7c683c1858a3d6ab2ea42d216501b83e4ae  $stream" | sha256sum -c -
echo "a899493d0cc14b04b38a2f41eb0f55f28b56b6d107003512006bedfa028c864d  $tmp/kl1_rows12/common.h" | sha256sum -c -
export K2RT46_EXTRACT="$root/tools/kl1/extract_image.py"
sed 's@/src/tools/kl1/extract_image.py@"$K2RT46_EXTRACT"@g' "$root/tools/kl1/build_kernel.sh" >"$tmp/helper.sh"
cp "$stream" "$tmp/stream.xpu"
(cd "$tmp" && git apply "$here/p16.patch")
source "$tmp/helper.sh"
for side in a b; do
    mkdir "$out/$side"
    (
        init_kl1 "$sdk"
        trap 'rm -rf -- "$build_root"' EXIT
        build_kl1 k2rt46_hc_encode "$tmp/cl/encode.xpu" "$out/$side/encode"
        build_kl1 k2rt44_q8_0_w8_stream_m1 "$stream" "$out/$side/ordered"
        build_kl1 k2rt46_hc_hd_p16 "$tmp/stream.xpu" "$out/$side/p16"
        build_kl1 k2rt46_hc_epi "$tmp/cl/epi.xpu" "$out/$side/epi"
    ) >"$out/$side.log" 2>&1 || { tail -20 "$out/$side.log"; exit 1; }
done
for role in encode ordered epi p16; do
    for ext in elf bin ll; do cmp "$out/a/$role.$ext" "$out/b/$role.$ext"; done
done
python3 -IB "$here/loaders.py" "$out/a" "$out/loaders"
