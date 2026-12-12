#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd /src
source tools/kl1/build_kernel.sh
case ${1:-split} in
    split) source_file=attention.xpu; entry=k2rt_attention12 ;;
    qkv) source_file=qkv.xpu; entry=k2rt_qkv12 ;;
    group) source_file=group.xpu; entry=k2rt_group12 ;;
    group_rows) source_file=group_rows.xpu; entry=k2rt_group_rows12 ;;
    group_codes) source_file=group_codes.xpu; entry=k2rt_group_codes12 ;;
    *) echo "expected split, qkv, group, group_rows or group_codes" >&2; exit 2 ;;
esac
for variant in a b; do
    (
        mkdir "/out/$variant"
        init_kl1 /pkg/sdk.tgz
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 "$entry" "/src/tensor/kl1_attention12/$source_file" "/out/$variant/block"
    ) 2>&1 | tee "/out/$variant.txt"
done
for ext in elf bin ll; do cmp "/out/a/block.$ext" "/out/b/block.$ext"; done
cmp /out/a/block.asm <(sed 's@^/out/b/block.elf:@/out/a/block.elf:@' /out/b/block.asm)
