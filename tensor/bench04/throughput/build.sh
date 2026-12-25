#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
sdk=$(realpath "${1:?SDK deps root}")
out=${2:?new build directory}
mkdir -- "$out"
c++ -std=c++17 -O2 -Wall -Wextra -Werror -I"$here/../../xdnn" -isystem "$sdk/xre/include" \
  -isystem "$sdk/xdnn/include" "$here/probe.cpp" \
  -L"$sdk/xdnn/so" -L"$sdk/xre/so" -Wl,-rpath,"$sdk/xdnn/so:$sdk/xre/so" \
  -Wl,-rpath-link,"$sdk/xre/so" -lxpuapi -lxpurt -l:libcrypto.so.3 -o "$out/k2rt-tops"
readelf -d "$out/k2rt-tops" > "$out/dynamic.txt"
sha256sum "$out/k2rt-tops" "$here/probe.cpp" "$here/../../xdnn/int8_fc.h" \
  "$sdk/xdnn/so/libxpuapi.so" "$sdk/xre/so/libxpurt.so" > "$out/build.sha256"
