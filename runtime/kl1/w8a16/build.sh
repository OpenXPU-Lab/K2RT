#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# From the root of K2RT. Compile only. No device calls.
set -euo pipefail
out=$(realpath -m "$1")
sdk=$(realpath "$2")
mkdir -p "$out"
if [ "$#" -ge 3 ]; then
  cp "$(realpath "$3")" "$out/libk2rt.so"
else
  rustc --edition=2021 -D warnings --cfg 'feature="dispatch"' -O --crate-type=cdylib --crate-name=k2rt runtime/lib.rs -o "$out/libk2rt.so"
fi
flags=(-std=c++17 -O2 -Wall -Wextra -Werror -ffp-contract=off -DK2RT_WITH_W8A16 -Iinclude -pthread)
sources=(runtime/pool_compute/kl1.cpp tensor/xdnn/w8a16/session.cpp runtime/kl1/w8a16/vllm.cpp)
g++ -fPIC -shared "${flags[@]}" "${sources[@]}" -isystem "$sdk/xtcl/include" -L"$out" -lk2rt \
  -L"$sdk/xre" -l:libxpurt.so.1 -L"$sdk/xtcl/so" -lxpuapi -Wl,-rpath,'$ORIGIN' -Wl,-z,defs \
  -o "$out/libk2rt-vllm.so"
LD_LIBRARY_PATH="$sdk/xre:$sdk/xtcl/so:$out" ldd -r "$out/libk2rt-vllm.so" | tee "$out/dependencies.log"
if grep -Eq 'not found|undefined symbol' "$out/dependencies.log"; then exit 1; fi
sha256sum "$out/"*.so "$sdk/xre/libxpurt.so.1" "$sdk/xtcl/so/libxpuapi.so" \
  runtime/*.rs runtime/resident/*.{rs,hpp} include/k2rt*.h tensor/xdnn/w8a16/*.{inc,cpp} \
  runtime/pool_compute/{kl1.cpp,provider.h} tensor/xdnn/{int8_fc.h,w8a16/host_corr.hpp} \
  runtime/kl1/w8a16/{build.sh,vllm.cpp} >"$out/hashes.log"
head -4 "$out/hashes.log"
