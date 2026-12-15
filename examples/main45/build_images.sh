#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# = 5 ]] || { echo 'usage: build_images.sh COMMUNITY_CHECKOUT Q6_SDK_TGZ FOLD_SDK_TGZ NEW_Q6_OUT NEW_FOLD_OUT' >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
up=$(realpath "$1")
sdk=$(realpath "$2")
fold_sdk=$(realpath "$3")
test "$(git -C "$up" rev-parse HEAD)" = 6c71021078922324176dfb38540399474d442a65
printf '%s  %s\n' 494086d47f284e7756a0f2303a1d1cd79df11455081eb7448fe485e2b90b7e3c "$sdk" | sha256sum -c -
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
git -C "$up" archive HEAD | tar -xf - -C "$scratch"
mkdir -- "$4" "$5"
q6=$(realpath "$4")
fold=$(realpath "$5")
for name in kunlun-q6-quant kunlun-q6-onchip; do
    cmp "$here/kernels/$name.xpu" "$scratch/kernels/$name.xpu"
done
for side in a b; do
    mkdir "$q6/$side" "$scratch/sdk-$side" "$fold/$side"
    tar -xzf "$sdk" -C "$scratch/sdk-$side"
    export XTDK_DIR="$scratch/sdk-$side/xtdk-llvm15-ubuntu1604_x86_64"
    export LD_LIBRARY_PATH="$XTDK_DIR/shlib:$XTDK_DIR/lib"
    for name in kunlun-q6-quant kunlun-q6-onchip; do
        bash "$scratch/cmake/compile-native.sh" "$scratch/kernels/$name.xpu" "$q6/$side"
    done
    (
        cd "$here/fold"
        unset XTDK_DIR LD_LIBRARY_PATH
        source tools/kl1/build_kernel.sh
        init_kl1 "$fold_sdk"
        trap 'rm -rf -- "$build_root"' EXIT
        build_kl1 k2rt_iq3s_fold43_m1 "$PWD/tensor/kl1_iq3s_fold43/correction.xpu" "$fold/$side/iq3_corr"
    )
done
for name in kunlun-q6-quant kunlun-q6-onchip; do
    for suffix in bin entry linked.elf; do
        cmp "$q6/a/$name.$suffix" "$q6/b/$name.$suffix"
    done
done
for suffix in bin elf ll; do
    cmp "$fold/a/iq3_corr.$suffix" "$fold/b/iq3_corr.$suffix"
done
python3 -IB "$here/verify.py" images "$q6/a/kunlun-q6-quant.bin" "$q6/a/kunlun-q6-onchip.bin" "$fold/a/iq3_corr.bin"
