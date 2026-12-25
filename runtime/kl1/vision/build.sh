#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# From the K2RT source root: bash runtime/kl1/vision/build.sh SDK RUST_CORE OUT_LIB
set -euo pipefail
sdk=$(realpath "$1")
core=$(realpath "$2")
output=$(realpath -m "$3")
mkdir -p "$output"
if [[ "$core" != "$output/libk2rt.so" ]]; then
    install -m 755 "$core" "$output/libk2rt.so"
fi

flags=(-std=c++17 -O2 -Wall -Wextra -Werror -fPIC -pthread -Iinclude
       -isystem "$sdk/xre/include" -isystem "$sdk/xdnn/include")
link=(-L"$output" -L"$sdk/xre/so" -Wl,-rpath,'$ORIGIN',-z,now,-z,defs)
g++ "${flags[@]}" -shared runtime/native_arena/arena.cpp runtime/native_arena/kl1.cpp \
    "${link[@]}" -lk2rt -l:libxpurt.so.1 -o "$output/libk2rt_native_arena.so"
g++ "${flags[@]}" -shared runtime/kl1/vision/resnet50.cpp "${link[@]}" -L"$sdk/xdnn/so" \
    -lk2rt_native_arena -lxpuapi -l:libxpurt.so.1 -o "$output/libk2rt_resnet50.so"
g++ "${flags[@]}" runtime/native_arena/test.cpp runtime/native_arena/arena.cpp \
    "${link[@]}" -lk2rt -o "$output/vision-arena-check"

export LD_LIBRARY_PATH="$output:$sdk/xre/so:$sdk/xdnn/so"
"$output/vision-arena-check"
ldd -r "$output/libk2rt_resnet50.so" > "$output/vision-linkage.log"
if grep -Eq 'not found|undefined symbol' "$output/vision-linkage.log"; then
    cat "$output/vision-linkage.log"
    exit 1
fi
grep -F "libk2rt.so => $output/libk2rt.so " "$output/vision-linkage.log"
grep -F "libk2rt_native_arena.so => $output/libk2rt_native_arena.so " "$output/vision-linkage.log"
grep -F "libxpuapi.so => $sdk/xdnn/so/libxpuapi.so " "$output/vision-linkage.log"
sha256sum "$output/libk2rt_native_arena.so" "$output/libk2rt_resnet50.so"
