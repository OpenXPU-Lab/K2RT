#!/bin/bash
# No executable linked to the vendor SDK is run here.
set -euo pipefail
out=$(realpath -m "$1")
sdk=$(realpath "$2")
mkdir -p "$out"
root=tensor/xdnn/w8_resident
rustc --edition=2021 -D warnings --cfg 'feature="dispatch"' --cfg 'feature="w8_resident"' \
  -O --crate-type=cdylib --crate-name=k2rt runtime/lib.rs -o "$out/libk2rt.so"
mkdir -p "$out/default"
rustc --edition=2021 -D warnings --cfg 'feature="dispatch"' \
  -O --crate-type=cdylib --crate-name=k2rt runtime/lib.rs -o "$out/default/libk2rt.so"
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -DK2RT_WITH_W8A16 -DK2RT_WITH_W8_RESIDENT -Iinclude -pthread)
g++ -fPIC -shared "${flags[@]}" runtime/pool_compute/kl1.cpp -isystem "$sdk/xtcl/include" \
  -L"$out" -lk2rt -L"$sdk/xre" -l:libxpurt.so.1 -L"$sdk/xtcl/so" -lxpuapi \
  -Wl,-rpath,'$ORIGIN' -Wl,-z,defs -o "$out/libk2rt-w8-dev.so"
readelf -d "$out/libk2rt-w8-dev.so" > "$out/dependencies.log"
nm -D -C "$out/libk2rt-w8-dev.so" | grep ' U ' > "$out/imports.log"
sha256sum "$out/"*.so "$out/default/libk2rt.so" "$sdk/xre/libxpurt.so.1" "$sdk/xtcl/so/libxpuapi.so" runtime/*.rs \
  runtime/resident/*.{rs,hpp} include/k2rt*.h tensor/xdnn/w8a16/submit.inc \
  runtime/pool_compute/kl1.cpp "$root"/* > "$out/hashes.sha256"
