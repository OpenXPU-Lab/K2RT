#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 3 ]] || { echo 'usage: bash build.sh K2RT_ROOT NATIVE17_SO NEW_OUT' >&2; exit 2; }
root=$(realpath "$1")
native=$(realpath "$2")
here=$(cd "$(dirname "$0")" && pwd)
mkdir -- "$3"
out=$(realpath "$3")
python3 -IB "$root/examples/main41/native/provider17/stage.py" "$root" "$out/provider"
cp "$here"/wide.{cpp,h} "$out/"
cp "$out/provider/include/k2rt.h" "$out/provider/backends/kl1/v04/provider.h" "$out/"
cd "$out"
"${CXX:-g++}" -O3 -std=c++17 -march=haswell -Wall -Wextra -Werror -fPIC -fno-fast-math -ffp-contract=off \
    -fvisibility=hidden -shared wide.cpp -L"$(dirname "$native")" -l:"$(basename "$native")" \
    -Wl,-z,defs,-z,now -o libwide53.so
test "$(nm -D --defined-only libwide53.so | awk '{print $3}')" = k2rt53_wide_v1
readelf -V libwide53.so | grep -F K2RT_Q414_1.0 >/dev/null
sha256sum libwide53.so
