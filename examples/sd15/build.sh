#!/usr/bin/env bash
# Compile the imported reference graph against the K2RT native scratch API.
set -euo pipefail
tree=$(realpath "$1")
out=$(realpath -m "$2")
sdk=$(realpath "$3")
native=$(realpath "$4")
mkdir -p "$out"
checked_source=$(mktemp -d)
trap 'rm -rf -- "$checked_source"' EXIT
python3 -B examples/sd15/w53_source.py "$tree" "$checked_source/source"
tree="$checked_source/source"
(
    cd "$tree"
    sha256sum unet/{trajectory.cpp,resident.h,reverse.h,fullpv.h,crosspv.h,geglu.h}
) > "$out/../sd-image-source.sha256"
cp "$native/"{libk2rt.so,libk2rt_native_arena.so} "$out/"
flags=(-O2 -std=c++17 -mf16c -ffp-contract=off -Iinclude -Iexamples/sd15 -isystem "$sdk/xtcl/include")
libs=(-L"$out" -lk2rt_native_arena -L"$sdk/xtcl/so" -lxpuapi -L"$sdk/xre" -l:libxpurt.so.1 -ldl
      -Wl,-rpath,'$ORIGIN:$ORIGIN/..',-z,now -Wl,-rpath-link,"$out")
if grep -Fq '#include "device_sampler.h"' "$tree/unet/trajectory.cpp"; then
    g++ "${flags[@]}" -fPIC -shared tensor/pointwise/pointwise.cpp -L"$sdk/xtcl/so" \
        -lxpuapi -Wl,-z,defs -o "$out/libk2rt_pointwise.so"
    libs+=(-lk2rt_pointwise)
    g++ "${flags[@]}" examples/sd15/sampler_check.cpp "${libs[@]}" -o "$out/k2rt-sampler-check"
    LD_LIBRARY_PATH="$out:$sdk/xtcl/so:$sdk/xre" "$out/k2rt-sampler-check" validate
fi
g++ "${flags[@]}" "$tree/unet/trajectory.cpp" "${libs[@]}" -o "$out/k2rt-sd-unet"
g++ "${flags[@]}" "$tree/vae/vae.cpp" "${libs[@]}" -o "$out/k2rt-sd-vae"
cp "$tree/unet/"{pipeline.py,prepare.py} "$out/"
if [ -f "$tree/unet/tokenizer.json" ]; then
    cp "$tree/unet/"{launch.py,tokenizer.json} "$out/"
fi
export LD_LIBRARY_PATH="$out:$sdk/xre:$sdk/xtcl/so"
ldd -r "$out/k2rt-sd-unet" "$out/k2rt-sd-vae" > "$out/../sd-ldd.log"
if grep -Eq 'not found|undefined symbol' "$out/../sd-ldd.log"; then cat "$out/../sd-ldd.log";exit 1; fi
sha256sum "$out/"*
