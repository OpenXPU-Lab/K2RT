#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
root="${K2RT_SDK_ARCHIVE_PREFIX:?set K2RT_SDK_ARCHIVE_PREFIX}"
xtdk=source-package-v3/toolchain/xtdk/lib/clang/10.0.1/include/xpu/kernel
temp=$(mktemp -d)
trap 'rm -r "$temp"' EXIT
tar -C "$temp" -xzf /pkg/sdk.tgz "$root/xre" "$root/xdnn" "$xtdk"
sdk="$temp/$root"
xre="$sdk/xre/so/libxpurt.so"
xdnn="$sdk/xdnn/so/libxpuapi.so"
sha256sum -c <<EOF
9eb81f80bf6be8c9d003afe27c4ecefa6aa50db4c92b0d3f9f2973dd721c09a0  $xre
a4b161ca8747c9ca6d39c8a4ce631fb6712044234cea5a98d35095eaaf11c90e  $xdnn
EOF
ln -sf libxpurt.so "$sdk/xre/so/libxpurt.so.1"
sha256sum "$sdk/xre/include/xpu/runtime.h" "$sdk/xdnn/include/xpu/refactor/fusion.h" "$sdk/xdnn/include/xpu/refactor/math.h" \
    "$temp/$xtdk"/{sdcdnn_header,cluster_header,simd}.h | sed "s|$temp/||g" > /out/sdk-headers.sha256
nm -D --defined-only "$xdnn" | c++filt | grep -Ei 'fc_fusion(_pc|_scale)?<|weight_only|gemv|block.*(quant|scale)|gpt_fc_fusion' > /out/xdnn-matrix-symbols.txt
grep -Ein 'fc_fusion|weight.only|gemv|broadcast_mul' "$sdk/xdnn/include/xpu/refactor/"{fusion,math}.h > /out/xdnn-matrix-headers.txt
for symbol in $(nm -D --defined-only "$xdnn" | awk '$3 ~ /fc_fusion_pcIaafa|fc_fusion_pcI7float16af|fc_fusionI7float16S3_S3_f|fc_fusionI7float16aff|gpt_fc_fusionI7float16/ {print $3}'); do
    objdump --disassemble="$symbol" "$xdnn" | c++filt > "/out/$symbol.asm"
done
grep -Ein 'MAC|FP16|INT8|INT16|INT4|scale|bf16|float16' "$temp/$xtdk/sdcdnn_header.h" \
    | head -n 110 > /out/xtdk-sdcdnn-capabilities.txt
objdump -d --start-address=0x512dfb0 --stop-address=0x512e400 "$xdnn" | c++filt > /out/pc-kl1-i8-target.asm
if [[ "${1:-audit}" == build ]]; then
    for arm in a b; do
        g++ -std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off \
            -isystem "$sdk/xre/include" -isystem "$sdk/xdnn/include" \
            /src/compact.cpp "$xdnn" "$xre" -ldl -Wl,-rpath-link,"$sdk/xre/so" \
            -o "$temp/compact-$arm"
    done
    cmp "$temp/compact-a" "$temp/compact-b"
    readelf -d "$temp/compact-a" > /out/compact-dynamic.txt
    nm -C "$temp/compact-a" | grep -E 'fc_fusion|broadcast_mul' > /out/compact-used-symbols.txt
    LD_LIBRARY_PATH="$sdk/xre/so:$sdk/xdnn/so" ldd -r "$temp/compact-a" > /out/compact-dependencies.txt
    if grep -E 'not found|undefined symbol' /out/compact-dependencies.txt; then exit 1; fi
    sha256sum "$temp/compact-a" "$temp/compact-b" | sed "s|$temp/||g" > /out/compact-binaries.sha256
    for nw in 128x128 2048x2048 6144x2048; do
        n=${nw%x*}
        k=${nw#*x}
        for m in 1 4; do
            LD_LIBRARY_PATH="$sdk/xre/so:$sdk/xdnn/so" "$temp/compact-a" host "$n" "$k" "$m" "/out/$nw.q8"
        done
    done > /out/host-check.jsonl
fi
