#!/usr/bin/env bash
set -euo pipefail
cd /src
source /src/tools/kl1/build_kernel.sh
sdk_local=$(mktemp /tmp/raw9-wide-package.XXXXXX)
trap 'rm -f -- "$sdk_local"' EXIT
cp -- /pkg/sdk.tgz "$sdk_local"
for arm in a b; do
    (
        mkdir "/out/$arm"
        init_kl1 "$sdk_local"
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 k2rt_raw9w /src/tensor/kl1_raw9/wide.xpu "/out/$arm/raw"
    ) 2>&1 | tee "/out/build-$arm.log"
done
for extension in bin elf ll; do cmp "/out/a/raw.$extension" "/out/b/raw.$extension"; done
cmp /out/a/raw.asm <(sed 's@^/out/b/raw.elf:@/out/a/raw.elf:@' /out/b/raw.asm)
