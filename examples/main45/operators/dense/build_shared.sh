#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# = 4 ]] || { echo 'usage: build_shared.sh COMMUNITY_CHECKOUT NATIVE_X86_XTDK_TGZ KL1_SDK_TGZ NEW_OUTPUT' >&2; exit 2; }
here=$(cd "$(dirname "$0")" && pwd)
up=$(realpath "$1")
sdk=$(realpath "$2")
kl1=$(realpath "$3")
test "$(git -C "$up" rev-parse HEAD)" = 6c71021078922324176dfb38540399474d442a65
printf '%s  %s\n' 494086d47f284e7756a0f2303a1d1cd79df11455081eb7448fe485e2b90b7e3c "$sdk" | sha256sum -c -
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
mkdir "$scratch/community" "$scratch/sdk" "$4"
out=$(realpath "$4")
git -C "$up" archive HEAD | tar -xf - -C "$scratch/community"
cmp "$here/upstream/kunlun-native-q4.xpu" "$scratch/community/kernels/kunlun-native-q4.xpu"
(
    source "$here/tools/kl1/build_kernel.sh"
    init_kl1 "$kl1"
    trap 'rm -rf -- "$build_root"' EXIT
    export QEMU_AARCH64="$tools_dir/emulation/usr/bin/qemu-aarch64-static"
    export AARCH64_SYSROOT="$tools_dir/emulation/usr/aarch64-linux-gnu"
    export XTDK_DIR="$xtdk"
    sed 's@"$XTDK/bin/$1"@"$QEMU_AARCH64" -L "$AARCH64_SYSROOT" "$XTDK/bin/$1"@' \
        "$scratch/community/cmake/compile-native.sh" > "$scratch/compile-aarch64.sh"
    bash "$scratch/compile-aarch64.sh" "$scratch/community/kernels/kunlun-native-q4.xpu" "$out"
)
tar -xzf "$sdk" -C "$scratch/sdk"
export XTDK_DIR="$scratch/sdk/xtdk-llvm15-ubuntu1604_x86_64"
unset LD_LIBRARY_PATH
for name in kunlun-q6-quant kunlun-q6-onchip; do
    bash "$scratch/community/cmake/compile-native.sh" "$scratch/community/kernels/$name.xpu" "$out"
done
for candidate in w13q5 out46; do
    python3 -IB "$here/verify_images.py" shared "$candidate" "$out"
done
