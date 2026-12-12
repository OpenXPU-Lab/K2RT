#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
cd /src
source tools/kl1/build_kernel.sh
kind=${1:-fixed}
case "$kind" in
    fixed) kernel=k2rt_bridge11 ;;
    fast) kernel=k2rt_bridge11_fast ;;
    dynamic) kernel=k2rt_bridge11_dynamic ;;
    dynamic_fast) kernel=k2rt_bridge11_dynamic_fast ;;
    dynamic_max) kernel=k2rt_bridge11_dynamic_max ;;
    rowscale) kernel=k2rt_rowscale11 ;;
    *) echo "expected fixed, fast, dynamic, dynamic_fast, dynamic_max or rowscale" >&2; exit 2 ;;
esac
for variant in a b; do
    (
        mkdir "/out/$variant"
        init_kl1 /pkg/sdk.tgz
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 "$kernel" "/src/tensor/kl1_bridge11/$kind.xpu" "/out/$variant/block"
    ) 2>&1 | tee "/out/$variant.txt"
done
for ext in elf bin ll; do cmp "/out/a/block.$ext" "/out/b/block.$ext"; done
cmp /out/a/block.asm <(sed 's@^/out/b/block.elf:@/out/a/block.elf:@' /out/b/block.asm)
