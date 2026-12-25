#!/usr/bin/env bash
set -euo pipefail
cd /src
out=$2
source tools/kl1/build_kernel.sh
init_kl1 "$1"
sha256sum tensor/kl1_panel/panel.xpu tensor/kl1_quant/contract.h
for arm in a b; do
    mkdir "$out/$arm"
    for phase in 0 1; do
        build_kl1 "k2rt_v03_panel_$phase" tensor/kl1_panel/panel.xpu "/tmp/panel_$phase" "-DPANEL_DECODE=$phase"
        cp /tmp/panel_"$phase".{asm,sections,ll,elf,bin} "$out/$arm/"
    done
done
for artifact in "$out/a/"*; do
    cmp "$artifact" "$out/b/$(basename "$artifact")"
done
