#!/usr/bin/env bash
set -euo pipefail
cd /src
archive=$(realpath "${1:?SDK archive}")
out=$(realpath "${2:?existing output directory}")
here=tensor/kl1_score
tmp=$(mktemp -d)
trap 'rm -r -- "$tmp"' EXIT
flags=(-std=c++17 -Wall -Wextra -Werror -O2 -ffp-contract=off)
g++ "${flags[@]}" -x c++ -DK2RT_SCORE_HOST -DSCORE_MODE=1 -DENTRY=score_qk_host \
  -c "$here/attention.xpu" -o "$tmp/qk.o"
g++ "${flags[@]}" -x c++ -DK2RT_SCORE_HOST -DSCORE_MODE=2 -DENTRY=score_pv_host \
  -c "$here/attention.xpu" -o "$tmp/pv.o"
g++ "${flags[@]}" -DK2RT_V03_DMA_AUDIT tensor/kl1_ops/host.cpp "$here/host_test.cpp" \
  "$tmp/qk.o" "$tmp/pv.o" -o "$tmp/attention-host"
"$tmp/attention-host" | tee "$out/host-check.log"

source tools/kl1/build_kernel.sh
for arm in a b; do
    (
        base="$out/cold-$arm"
        mkdir -p "$base"
        init_kl1 "$archive"
        trap 'rm -r -- "$build_root"' EXIT
        build_kl1 k2rt_score_qk "$here/attention.xpu" "$base/qk" -DSCORE_MODE=1
        build_kl1 k2rt_score_pv "$here/attention.xpu" "$base/pv" -DSCORE_MODE=2
        build_kl1 k2rt_v03_attention_scores tensor/kl1_ops/ops.xpu "$base/stock-qk" -DOP=7
        build_kl1 k2rt_v03_attention_values tensor/kl1_ops/ops.xpu "$base/stock-pv" -DOP=9
    ) 2>&1 | tee "$out/build-$arm.log"
done
for name in qk pv stock-qk stock-pv; do
    cmp "$out/cold-a/$name.bin" "$out/cold-b/$name.bin"
    cmp "$out/cold-a/$name.elf" "$out/cold-b/$name.elf"
done
