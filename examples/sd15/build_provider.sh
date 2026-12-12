#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Build the reviewed host provider without device nodes.
set -euo pipefail

if [[ $# != 3 ]]; then
    echo 'Usage: build_provider.sh PREPARED_DIR BUILD_SDK RUST_DSO' >&2
    exit 2
fi
out=$(realpath "$1")
sdk=$(realpath "$2")
rust=$(realpath "$3")
here=$(dirname "$(realpath "$0")")
cd "$here/../.."
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1
if [[ -e /dev/xpuctrl || -e /dev/xpu0 || -e /dev/xpu1 ]]; then
    echo 'W53 build requires a device-free environment' >&2
    exit 1
fi
(
    cd "$out"
    sha256sum -c --strict host-source.sha256 > host-source.log
)

app=$out/release
mkdir "$app"
bash runtime/native_arena/build.sh "$out/native" "$sdk" "$rust" > "$out/native-build.log"
cp "$out/native/bin/"{libk2rt.so,libk2rt_native_arena.so} "$app/"

flags=(-O2 -std=c++17 -mf16c -ffp-contract=off -Iinclude -I"$out" -I"$out/source/unet" -I"$here"
       -isystem "$sdk/xtcl/include")
libs=(-L"$app" -lk2rt_native_arena -L"$sdk/xtcl/so" -lxpuapi -L"$sdk/xre" -l:libxpurt.so.1 -ldl
      -Wl,-rpath,'$ORIGIN',-z,now,-z,defs)
g++ "${flags[@]}" -fPIC -shared tensor/pointwise/pointwise.cpp -L"$sdk/xtcl/so" -lxpuapi \
    -Wl,-z,defs -o "$app/libk2rt_pointwise.so"
g++ "${flags[@]}" "$out/source/unet/trajectory.cpp" "${libs[@]}" -lk2rt_pointwise -o "$app/k2rt-sd-unet"
g++ "${flags[@]}" "$out/source/vae/vae.cpp" "${libs[@]}" -o "$app/k2rt-sd-vae"
cp "$out/source/unet/"{pipeline.py,prepare.py,tokenizer.json} "$app/"

for worker in k2rt-sd-{unet,vae}; do
    log=$out/$worker.ldd
    LD_LIBRARY_PATH="$app:$sdk/xtcl/so:$sdk/xre" ldd -r "$app/$worker" > "$log"
    if grep -Eq 'not found|undefined symbol' "$log"; then
        cat "$log" >&2
        exit 1
    fi
    for lib in libk2rt.so libk2rt_native_arena.so; do
        grep -F "$lib => $app/$lib " "$log" > /dev/null
    done
    grep -F "libxpuapi.so => $sdk/xtcl/so/libxpuapi.so " "$log" > /dev/null
    grep -F "libxpurt.so.1 => $sdk/xre/libxpurt.so.1 " "$log" > /dev/null
done
if grep -Fq '#include "device_sampler.h"' "$out/source/unet/trajectory.cpp"; then
    grep -F "libk2rt_pointwise.so => $app/libk2rt_pointwise.so " "$out/k2rt-sd-unet.ldd" > /dev/null
fi
(cd "$app" && sha256sum * > SHA256SUMS && sha256sum -c --strict SHA256SUMS)
