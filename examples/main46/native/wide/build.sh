#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
[[ $# == 3 ]] || { echo 'usage: bash build.sh K2RT_ROOT NATIVE17_SO NEW_OUT' >&2; exit 2; }
root=$(realpath "$1")
native=$(realpath "$2")
here=$(cd "$(dirname "$0")" && pwd)
bash "$here/rows-test/build.sh" "$root" "$native" "$here/resident" "$here/dispatch" "$3"
out=$(realpath "$3")
cp "$here"/wide.{cpp,h} "$out/"
cp "$out/provider/include/k2rt.h" "$out/provider/backends/kl1/v04/provider.h" "$out/"
cd "$out"
"${CXX:-g++}" -O3 -std=c++17 -march=haswell -Wall -Wextra -Werror -fPIC -fno-fast-math -ffp-contract=off \
    -fvisibility=hidden -shared wide.cpp -L"$(dirname "$native")" -l:"$(basename "$native")" \
    -Wl,-z,defs,-z,now -o libwide46b.so
test "$(nm -D --defined-only libwide46b.so | awk '{print $3}')" = k2rt46_wide_v1
readelf -V libwide46b.so | grep -F K2RT_Q414_1.0 >/dev/null
sha256sum libwide46b.so
