#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd /src
package=${1:?Supply the pinned XTDK build archive}
kernels=${2:?Supply the upstream kernels directory}
license=${3:?Supply upstream LICENSE}
script=${4:?Supply the upstream compile-xpu.sh}
out=${5:?Supply a fresh output directory}
python3 -B -m examples.reuse13.flash14_prepare source --kernels "$kernels" --license "$license" --compile-script "$script"
source tools/kl1/build_kernel.sh
for side in a b; do
    (
        mkdir -p "$out"
        mkdir "$out/$side"
        init_kl1 "$package"
        trap 'rm -r -- "$build_root"' EXIT
        export XTDK_DIR="$xtdk"
        export AARCH64_SYSROOT="$tools_dir/emulation/usr/aarch64-linux-gnu"
        export QEMU_AARCH64="$tools_dir/emulation/usr/bin/qemu-aarch64-static"
        for name in kq-reuse1024 online-ordered pv-wide range; do
            stem=kunlun-flash-$name
            bash "$script" "$kernels/$stem.xpu" "$out/$side"
            xt_build_tool llvm-objdump -d "$out/$side/$stem.linked.elf" > "$out/$side/$stem.asm"
        done
    )
done
